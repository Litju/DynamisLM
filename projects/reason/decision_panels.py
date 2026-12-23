# ruff: noqa: E501, RUF001 - authored public case text and displayed arithmetic
"""Fresh selection and comparison lineages. First member warrants the focal proposition."""

from __future__ import annotations

import math

from projects.reason.conversation.core import Number, _evaluate
from projects.reason.decision_cases import Branch, Decision, pair

RETENTION = ("reversal-test", "apex-clock", "belt-scaling")


def branch(
    evidence: str,
    role: str,
    expression: str,
    value: float,
    unit: str,
    reason: str,
    missing: str = "",
) -> Branch:
    """Recompute the author-supplied display independently before it becomes a target."""
    computed = _evaluate(expression)
    if computed is None or not math.isclose(computed, value, abs_tol=1e-10, rel_tol=0):
        raise ValueError(f"unverified {role} procedure")
    working = f"{role}: {expression} = {value:g} {unit}."
    return Branch(evidence, working, Number(role, value, unit, 0.001), reason, missing)


def comparison(draw: int) -> tuple[Decision, ...]:
    if draw not in (0, 1):
        raise ValueError("only the frozen two draws are registered")
    i = draw
    m = 50 + 10 * i
    v = 2 + i
    t = 200 + 50 * i
    f = 700 + 100 * i
    d = 8 + 2 * i
    k = 30 + 10 * i
    pairs = (
        pair(
            "reversal-test",
            1,
            f"A {m} kg sled moves east at 2 m/s. East is positive. One short horizontal interaction follows.",
            "Find the signed exit velocity and say whether the exit direction is opposite to the initial direction.",
            "Is the sled moving west at exit?",
            branch(
                f"Its net impulse is −{3 * m} N·s.",
                "Exit velocity",
                f"2 - {3 * m} / {m}",
                -1,
                "m/s",
                "The opposing impulse exceeds the initial eastward momentum. Motion ends westward.",
            ),
            branch(
                f"Its net impulse is −{2 * m} N·s.",
                "Exit velocity",
                f"2 - {2 * m} / {m}",
                0,
                "m/s",
                "The net impulse cancels initial momentum exactly. It ends at rest, without a westward exit velocity.",
            ),
            i,
        ),
        pair(
            "apex-clock",
            2,
            f"After release a ball rises from a hand at {v} m/s vertically. Use downward acceleration 10 m/s² with no air drag. A camera tracks the uninterrupted flight.",
            "Give the time to the apex from release and determine if the flash occurred strictly before the apex.",
            "Did the flash precede the apex?",
            branch(
                f"Flash time was {100 * v - 10} ms from release.",
                "Apex time",
                f"{v} / 10",
                v / 10,
                "s",
                "At the apex upward speed has fallen to zero. The flash came 10 ms earlier.",
            ),
            branch(
                f"Flash time was {100 * v + 10} ms from release.",
                "Apex time",
                f"{v} / 10",
                v / 10,
                "s",
                "The zero-speed instant precedes the flash by 10 ms. The ball was descending.",
            ),
            i,
        ),
        pair(
            "belt-scaling",
            3,
            f"In steady motion a calibrated encoder advances by {t} mm per pulse and produces 8 pulses each second. A technician records a speed in m/s.",
            "Calculate the speed and judge whether the recorded value agrees with the encoder.",
            "Does the recorded speed match the pulse data?",
            branch(
                f"The log says {t * 8 / 1000:g} m/s.",
                "Belt speed",
                f"{t} × 8 / 1000",
                t * 8 / 1000,
                "m/s",
                "The pulses give distance per second in millimetres. Scaling by one thousand confirms the log.",
            ),
            branch(
                f"The log says {t * 8 / 100:g} m/s.",
                "Belt speed",
                f"{t} × 8 / 1000",
                t * 8 / 1000,
                "m/s",
                "The log is ten times the converted speed. A metre contains one thousand millimetres.",
            ),
            i,
        ),
        pair(
            "hysteresis",
            4,
            f"An exact two-branch load calibration maps a display of {f} N to {f - 5} N during increasing load and {f + 7} N during decreasing load. The ongoing ramp is strictly monotone. The display now reads {f} N.",
            "Give the smallest compatible true load and state whether the reading fixes it uniquely.",
            "Is the current true load uniquely determined?",
            branch(
                "A synchronized reference confirms the ramp is increasing.",
                "Lowest load",
                f"{f} - 5",
                f - 5,
                "N",
                "The increasing branch applies and gives a unique value.",
            ),
            branch(
                "A synchronized reference confirms only that the ramp is monotone.",
                "Lowest load",
                f"{f} - 5",
                f - 5,
                "N",
                f"Both directions are possible. The other branch gives {f + 7} N.",
                "the direction of the current ramp",
            ),
            i,
        ),
        pair(
            "cross-talk",
            4,
            f"Plate L reads {f} N. Its circuit adds 0.1 times the simultaneous true force on plate R to L's true load. R has an exact separate readout of {t} N.",
            "Recover the L load where justified. Otherwise report L's display and explain what is lacking.",
            "Can the recorded right force be used to correct L?",
            branch(
                "The two readings are from a common instant.",
                "L true load",
                f"{f} - 0.1 × {t}",
                f - t / 10,
                "N",
                "Subtract the simultaneous right-channel contribution.",
            ),
            branch(
                "The R reading is from the next step, with no relation between steps stipulated.",
                "L display",
                str(f),
                f,
                "N",
                "Cross-talk depends on R at the L sample. The next step does not establish that load.",
                "the simultaneous force on R",
            ),
            i,
        ),
        pair(
            "resolution-threshold",
            5,
            f"A digital jump scale reports {k} cm after rounding to the nearest 2 cm. Either rounding direction is allowed at a tie. There are no other errors.",
            "Give the highest compatible height and decide whether every compatible height is below the stated ceiling.",
            "Is the true height strictly below the ceiling?",
            branch(
                f"The ceiling is {k + 2} cm.",
                "Highest height",
                f"{k} + 1",
                k + 1,
                "cm",
                "Half an increment above the display remains below the ceiling.",
            ),
            branch(
                f"The ceiling is {k + 1} cm.",
                "Highest height",
                f"{k} + 1",
                k + 1,
                "cm",
                "The upper tie is compatible and equals the ceiling. Strict inequality is not established.",
            ),
            i,
        ),
        pair(
            "coverage-type",
            5,
            f"A laboratory quotes {f} N with a symmetric margin of {d} N. A clinician asks whether the measurement rules out all true forces above the upper endpoint.",
            "Calculate the upper endpoint and answer the question about certainty.",
            "Is the upper endpoint a guaranteed limit on true force?",
            branch(
                "The stated margin bounds absolute error for every reading under the present conditions.",
                "Upper endpoint",
                f"{f} + {d}",
                f + d,
                "N",
                "Under that deterministic bound the true value cannot exceed the endpoint.",
            ),
            branch(
                "The stated margin is the half-width of a 95% confidence interval for this force.",
                "Upper endpoint",
                f"{f} + {d}",
                f + d,
                "N",
                "Confidence coverage does not exclude every larger value.",
                "an applicable deterministic bound to guarantee a maximum",
            ),
            i,
        ),
        pair(
            "energy-direction",
            6,
            f"A {m} kg frictionless cart moves on a straight line with kinetic energy {2 * m} J. North is positive.",
            "Determine the speed and explain whether signed velocity follows.",
            "Is the sign of velocity determined?",
            branch(
                "A synchronized beam pair records passage toward the south.",
                "Speed",
                f"√(2 × {2 * m} / {m})",
                2,
                "m/s",
                "Energy gives magnitude. The beam order fixes the negative sign, so the velocity is −2 m/s.",
            ),
            branch(
                "A beam records only passage time on the north-south line.",
                "Speed",
                f"√(2 × {2 * m} / {m})",
                2,
                "m/s",
                "Squaring the velocity removes the sign. Either direction is compatible.",
                "a directional observation",
            ),
            i,
        ),
        pair(
            "series-elasticity",
            6,
            f"Two ideal linear springs in series carry a common tension of {t} N. The total extension is 0.10 m. Both stiffnesses are positive.",
            "Find effective stiffness and decide whether the individual stiffnesses can be identified.",
            "Are the two individual stiffnesses determined?",
            branch(
                "The springs are known to have equal stiffness.",
                "Effective stiffness",
                f"{t} / 0.10",
                10 * t,
                "N/m",
                f"The extension splits equally. Each stiffness is {20 * t} N/m.",
            ),
            branch(
                "The springs are known to have equal unstretched length.",
                "Effective stiffness",
                f"{t} / 0.10",
                10 * t,
                "N/m",
                "Only lengths are known equal. The extension split and individual stiffnesses are unidentified.",
                "one spring's extension at this load",
            ),
            i,
        ),
        pair(
            "window-membership",
            7,
            f"Two labs report mean force of {f} N and {f + 30} N from independent sensors observing the same effort with possible measurement error. The first window spans 0–200 ms from a shared trigger and both use uniform weighting. The force can vary over time.",
            "Calculate second minus first and decide whether this is a comparison of estimates over the same interval.",
            "Do both reports average the same time window?",
            branch(
                "The second uses 0.00–0.20 s from the trigger.",
                "Difference",
                f"{f + 30} - {f}",
                30,
                "N",
                "Converting seconds to milliseconds aligns both boundaries. The estimates disagree despite matching windows.",
            ),
            branch(
                "The second uses 0.02–0.22 s from the trigger.",
                "Difference",
                f"{f + 30} - {f}",
                30,
                "N",
                "Equal durations do not align the windows. The second begins 20 ms later.",
                "the second estimate over the same first 200 ms",
            ),
            i,
        ),
        pair(
            "normalisation-base",
            7,
            f"A player's two power scores are {k} and {k + 2} W/kg. The intended denominator is body mass alone. The player wears a 6 kg vest on both visits. The first report uses body mass alone.",
            "Give the raw difference in W/kg and determine whether it compares the intended quantity.",
            "Do both reports use the intended denominator?",
            branch(
                "The second divides by body mass excluding the vest.",
                "Reported difference",
                f"{k + 2} - {k}",
                2,
                "W/kg",
                "Both scores use the body-only convention. Their difference is on that scale.",
            ),
            branch(
                "The second divides by body mass including the vest.",
                "Reported difference",
                f"{k + 2} - {k}",
                2,
                "W/kg",
                "The denominator changed. The difference mixes two conventions.",
                "the second score normalized to body mass alone",
            ),
            i,
        ),
        pair(
            "conditioning-on-response",
            8,
            f"Every enrolled athlete was randomized individually. The study has no interference, complete follow-up and full adherence. Mean gains in the reported treatment and control groups are {d} and 4 cm. Assignment was the only designed difference.",
            "Compute the reported contrast and say whether it provides a randomization-based estimate for all enrolled athletes.",
            "Does randomization justify using the displayed contrast for the full enrolled group?",
            branch(
                "The summary includes every randomized participant.",
                "Contrast",
                f"{d} - 4",
                d - 4,
                "cm",
                "The comparison retains allocation and estimates the study effect. Precision is not given.",
            ),
            branch(
                "The summary includes participants who improved after assignment and excludes all other participants, who exist in both arms.",
                "Contrast",
                f"{d} - 4",
                d - 4,
                "cm",
                "Selecting on outcome destroys the full-cohort randomized comparison.",
                "all randomized outcomes or full-arm means",
            ),
            i,
        ),
    )
    return tuple(r for g in pairs for r in g)


def selection() -> tuple[Decision, ...]:
    pairs = (
        pair(
            "speed-trap",
            1,
            "A runner covers the 6 m between two gates in 0.75 s without reversing.",
            "Compute mean speed and say whether it determines the speed at the exit gate.",
            "Does the gate measurement determine final speed?",
            branch(
                "The runner maintained a steady speed.",
                "Mean speed",
                "6 / 0.75",
                8,
                "m/s",
                "Constant speed makes the final speed equal to this mean.",
            ),
            branch(
                "The runner's acceleration varied over the interval.",
                "Mean speed",
                "6 / 0.75",
                8,
                "m/s",
                "The elapsed time fixes the average but not the end value.",
                "a local velocity measurement or a sufficient motion model",
            ),
        ),
        pair(
            "area-averaging",
            3,
            "Two nonoverlapping pressure zones report 100 kPa and 200 kPa. These are uniform within each zone and cover the complete contact area.",
            "Compute area-weighted pressure. Is the unweighted mean valid here?",
            "Would giving both zones equal weight recover mean pressure over the contact?",
            branch(
                "Zone areas are 20 and 20 cm².",
                "Mean pressure",
                "(100 + 200) / 2",
                150,
                "kPa",
                "The areas match, so each contributes half.",
            ),
            branch(
                "Zone areas are 10 and 30 cm².",
                "Mean pressure",
                "(100 + 3 × 200) / 4",
                175,
                "kPa",
                "The high-pressure zone has triple the area and needs triple the weight.",
            ),
        ),
        pair(
            "admissible-temperature",
            4,
            "A sensor displays 533 N. A correction of minus 13 N is validated exactly for this serial number from 15 through 25 degrees Celsius. Outside that range its zero can change unpredictably.",
            "Find the corrected reading or report the raw display if only that is defensible. Explain.",
            "Does this validation authorize the correction?",
            branch(
                "The measurement took place at 25 degrees Celsius.",
                "Corrected load",
                "533 - 13",
                520,
                "N",
                "The inclusive upper boundary is in the validated range.",
            ),
            branch(
                "The measurement took place at 26 degrees Celsius.",
                "Raw display",
                "533",
                533,
                "N",
                "This temperature falls outside the validated interval.",
                "an applicable calibration at the measurement temperature",
            ),
        ),
        pair(
            "squad-composition",
            7,
            "The arithmetic mean jump height in a squad went from 32 to 34 cm, measured on the same device and protocol.",
            "State the difference of means and whether it identifies the mean within-player change for the starting squad.",
            "Does the difference identify the original players' mean change?",
            branch(
                "The same ten players each contributed one jump on each occasion.",
                "Difference",
                "34 - 32",
                2,
                "cm",
                "Equal weights and identical membership make the mean of changes equal the change in means.",
            ),
            branch(
                "Ten players contributed once per visit, with three players replaced before the second visit.",
                "Difference",
                "34 - 32",
                2,
                "cm",
                "Replacements leave the original players' mean change unidentified.",
                "follow-up scores for the original squad excluding the replacements",
            ),
        ),
    )
    return tuple(r for g in pairs for r in g)
