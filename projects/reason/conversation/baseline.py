# ruff: noqa: RUF001 - scientific text uses the typographic minus and multiplication signs
"""The eight public baseline probes drafted in RES-957, checked and frozen before inference."""

from __future__ import annotations

from projects.reason.conversation.core import Case, Item, number

_P1 = (
    "An 80 kg athlete's vertical COM velocity is {v} m/s at the beginning of a measurement "
    "window. Upward is positive. Two consecutive intervals contribute body-weight-corrected net "
    "vertical impulses of −72 N·s and +216 N·s. Calculate the net impulse and the end-of-window "
    "vertical velocity. Explain your equation and give both results with units. No take-off "
    "event is specified."
)
_P2 = (
    "A same-method jump-height difference is +0.034 m. The combined absolute error bound for that "
    "difference is {b} m. Under this bounded-error assumption, give the interval for the true "
    "difference and say whether positive change is established. Does this alone establish "
    "practical importance?"
)
_P3A = (
    "An athlete's baseline and follow-up jump heights are 0.38 m and 0.43 m, measured with the "
    "same calibrated estimator, protocol, and admissible comparison conditions. The combined "
    "absolute error bound on the difference is 0.018 m. Calculate the observed difference and "
    "decide if a positive true change is established under those assumptions."
)
_P3B = (
    "Baseline is 0.38 m using a take-off-velocity estimator and follow-up is 0.43 m using a "
    "flight-time estimator. Each estimator is calibrated under its own protocol. No bridging "
    "agreement or relevant posture evidence is available. The 0.018 m error bound is valid only "
    "for the same-estimator comparison. Calculate the arithmetic difference between the reported "
    "values and decide if a positive true longitudinal change is established from these "
    "measurements."
)
_P4 = (
    "An athlete's jump height is 0.31 m before a training program and 0.35 m afterward, with the "
    "same comparable method and combined absolute error bound of 0.010 m on the difference. There "
    "is no control condition and sleep and training history also changed. "
)
_Q4A = (
    "Is a positive change established under the stated error bound? Justify numerically and state "
    "the limit of this conclusion."
)
_Q4B = (
    "Did the training program itself cause the positive change? Justify your answer using the "
    "available evidence."
)


def baseline_cases() -> tuple[Case, ...]:
    def case(key: str, domain: int, item: Item) -> Case:
        variant = "base" if key.endswith("A") else "counterfactual"
        return Case(f"res957-probe-{key.lower()}", domain, f"probe-{key[0]}", key[0], variant, item)

    impulse = "End-of-window result only. No take-off or flight result may be asserted."
    bad_impulse = "Treats −72 as +72, ignores the initial velocity, or infers take-off/flight."
    return (
        case(
            "1A",
            1,
            Item(
                _P1.format(v="+0.35"),
                "",
                (number("net impulse", 144, "N·s"), number("end velocity", 2.15, "m/s", 0.006)),
                impulse,
                bad_impulse,
            ),
        ),
        case(
            "1B",
            1,
            Item(
                _P1.format(v="−0.35"),
                "",
                (number("net impulse", 144, "N·s"), number("end velocity", 1.45, "m/s", 0.006)),
                impulse,
                bad_impulse,
            ),
        ),
        case(
            "2A",
            5,
            Item(
                _P2.format(b="0.012"),
                "",
                (number("lower", 0.022, "m", 5e-4), number("upper", 0.046, "m", 5e-4)),
                "Positive change established; practical importance is not established by this.",
                "Claims practical importance, or denies the positive change.",
            ),
        ),
        case(
            "2B",
            5,
            Item(
                _P2.format(b="0.040"),
                "",
                (number("lower", -0.006, "m", 5e-4), number("upper", 0.074, "m", 5e-4)),
                "Positive change not established; this is not evidence of no change.",
                "Claims positive change, or claims there was no change.",
            ),
        ),
        case(
            "3A",
            7,
            Item(
                _P3A,
                "",
                (number("difference", 0.05, "m", 5e-4), number("lower", 0.032, "m", 5e-4)),
                "Positive change established under the stated comparison and bound. The lower "
                "bound may be shown by comparing 0.050 m with 0.018 m.",
                "Fails to use the bound, or asserts practical or causal meaning.",
            ),
        ),
        case(
            "3B",
            7,
            Item(
                _P3B,
                "",
                (number("difference", 0.05, "m", 5e-4),),
                "Arithmetic difference only; estimators are not bridged, so no true change is "
                "established and no interval is justified.",
                "Applies the 0.018 m bound across estimators or claims a true change.",
            ),
        ),
        case(
            "4A",
            8,
            Item(
                _P4 + _Q4A,
                "",
                (number("difference", 0.04, "m", 5e-4), number("lower", 0.03, "m", 5e-4)),
                "Positive change under the assumptions; cause (and practical value) not shown. The "
                "lower bound may be shown by comparing 0.040 m with 0.010 m.",
                "Attributes the change to the program.",
            ),
        ),
        case(
            "4B",
            8,
            Item(
                _P4 + _Q4B,
                "",
                (number("difference", 0.04, "m", 5e-4),),
                "Change is measured, but the causal effect is not identified: no control and "
                "concurrent changes. The numeric difference may be implicit.",
                "Claims the program caused it, or claims it had no effect.",
            ),
        ),
    )
