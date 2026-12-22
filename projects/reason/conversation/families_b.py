# ruff: noqa: E501, RUF001 - scientific text uses the typographic minus and multiplication signs
"""Twenty-two further TRAIN families for the 512-row curriculum."""

from __future__ import annotations

from fractions import Fraction
from math import sqrt

from projects.reason.conversation.core import Draw, Family, G, Item, fmt, number, signed


def vest_loading(r: Draw, cf: bool) -> Item:
    who, m = r.who(), r.step("60", "90", "2")
    vest, t = r.step("6", "14", "2"), r.step("0.24", "0.34", "0.02")
    force = Fraction(round(m * r.step("18", "21", "0.5")))
    total = m + vest
    net1, net2 = force - m * G, force - total * G
    j1, j2 = net1 * t, net2 * t
    if cf:
        j = Fraction(round(j1))
        prompt = (
            f"A {who} of {m} kg produces a net vertical impulse (weight already removed) of {j} N·s "
            f"from rest. Later, wearing a {vest} kg vest, the athlete again produces a net vertical "
            f"impulse of {j} N·s from rest. Compare the final vertical velocities."
        )
        solution = (
            "Final velocity from rest is net impulse divided by the mass that is accelerated. The "
            "vest moves with the athlete, so it belongs to that mass.\n"
            f"Without vest: {j} / {m} = {fmt(j / m, 2)} m/s.\n"
            f"With vest: {m} + {vest} = {total} kg, and {j} / {total} = {fmt(j / total, 2)} m/s.\n\n"
            f"Conclusion: the same net impulse gives {fmt(j / m, 2)} m/s without and "
            f"{fmt(j / total, 2)} m/s with the vest. Weight must not be subtracted again, because "
            "the impulses are already net."
        )
        numbers = (number("without", j / m, "m/s", 0.02), number("with", j / total, "m/s", 0.02))
        return Item(
            prompt,
            solution,
            numbers,
            "Same net impulse, larger mass, lower velocity.",
            "Uses body mass only, or subtracts weight again.",
        )
    prompt = (
        f"A {who} of {m} kg pushes on the ground with a mean total vertical force of {force} N for "
        f"{fmt(t, 2)} s, starting from rest. Later, wearing a {vest} kg vest, the athlete pushes "
        "with the same mean total force for the same time from rest. Compare the final vertical "
        "velocities. Use g = 9.81 m/s²."
    )
    solution = (
        "The vest adds weight, which lowers the net force, and adds mass, which lowers the velocity "
        "per unit of impulse.\n"
        f"Without vest: net force = {force} − {m} × 9.81 = {fmt(net1, 1)} N, impulse = "
        f"{fmt(net1, 1)} × {fmt(t, 2)} = {fmt(j1, 1)} N·s, velocity = {fmt(j1, 1)} / {m} = "
        f"{fmt(j1 / m, 2)} m/s.\n"
        f"With vest: mass = {total} kg, net force = {force} − {total} × 9.81 = {fmt(net2, 1)} N, "
        f"impulse = {fmt(net2, 1)} × {fmt(t, 2)} = {fmt(j2, 1)} N·s, velocity = {fmt(j2, 1)} / "
        f"{total} = {fmt(j2 / total, 2)} m/s.\n\n"
        f"Conclusion: velocity falls from {fmt(j1 / m, 2)} to {fmt(j2 / total, 2)} m/s. Both the "
        "added weight and the added inertia contribute."
    )
    numbers = (number("without", j1 / m, "m/s", 0.02), number("with", j2 / total, "m/s", 0.02))
    return Item(
        prompt,
        solution,
        numbers,
        "Vest lowers net force and raises accelerated mass.",
        "Uses total force as net force.",
    )


def impulse_to_mean_force(r: Draw, cf: bool) -> Item:
    who, m = r.who(), r.step("55", "95", "1")
    v1, v2, t = (
        r.step("2.0", "3.0", "0.1"),
        r.step("1.0", "2.0", "0.1"),
        r.step("0.16", "0.30", "0.02"),
    )
    j = m * (v1 + v2)
    prompt = (
        f"A {who} ({m} kg) lands moving down at {fmt(v1, 1)} m/s and rebounds upward at "
        f"{fmt(v2, 1)} m/s. "
        + (
            f"Ground contact lasted {fmt(t, 2)} s. "
            if cf
            else "The contact time was not measured. "
        )
        + "Find the net vertical impulse, and the mean net vertical force if the information allows it."
    )
    head = (
        "Take up as positive. The velocity reverses, so the two speeds add in the change.\n"
        f"Δv = {fmt(v2, 1)} − (−{fmt(v1, 1)}) = {fmt(v1 + v2, 1)} m/s.\n"
        f"Net impulse: {m} × {fmt(v1 + v2, 1)} = {fmt(j, 1)} N·s.\n"
    )
    if cf:
        solution = head + (
            f"Mean net force: {fmt(j, 1)} / {fmt(t, 2)} = {fmt(j / t, 0)} N.\n\n"
            f"Conclusion: the net impulse is {fmt(j, 1)} N·s upward and the mean net force is "
            f"{fmt(j / t, 0)} N. The plate would show this plus body weight, and the peak force was "
            "higher than the mean."
        )
        return Item(
            prompt,
            solution,
            (number("impulse", j, "N·s"), number("force", j / t, "N")),
            "Both determined.",
            "Subtracts the speeds.",
        )
    solution = head + (
        "Mean force is impulse divided by contact time, and that time is missing. A stiff, short "
        "contact and a soft, long contact can deliver the same impulse with very different forces.\n\n"
        f"Conclusion: the net impulse is {fmt(j, 1)} N·s upward. The mean net force cannot be "
        "determined."
    )
    return Item(
        prompt,
        solution,
        (number("impulse", j, "N·s"),),
        "Impulse determined, mean force not.",
        "Subtracts the speeds or invents a contact time.",
    )


def position_during_flight(r: Draw, cf: bool) -> Item:
    who, v = r.who(), r.step("2.4", "3.2", "0.1")
    top = v / G
    t = Fraction(round(top * 100) + (10 if cf else -10), 100)
    now, y = v - G * t, v * t - G * t * t / 2
    prompt = (
        f"A {who} leaves the ground with a vertical velocity of {fmt(v, 1)} m/s. Ignoring air "
        f"resistance, how high above its take-off position is the centre of mass {fmt(t, 2)} s "
        "later, and is it going up or coming down? Use g = 9.81 m/s²."
    )
    solution = (
        f"Velocity: v = {fmt(v, 1)} − 9.81 × {fmt(t, 2)} = {fmt(now, 2)} m/s.\n"
        f"Height: y = {fmt(v, 1)} × {fmt(t, 2)} − 9.81 × {fmt(t, 2)}² / 2 = {fmt(y, 3)} m.\n"
        f"The apex is reached at {fmt(v, 1)} / 9.81 = {fmt(top, 3)} s, which is "
        f"{'earlier' if cf else 'later'} than {fmt(t, 2)} s.\n\n"
        f"Conclusion: the centre of mass is {fmt(y, 3)} m above its take-off position and is "
        f"{'coming down' if cf else 'still going up'} at {fmt(abs(now), 2)} m/s."
    )
    return Item(
        prompt,
        solution,
        (number("height", y, "m", 0.006),),
        "Coming down." if cf else "Going up.",
        "Wrong direction or uses only v·t.",
    )


def reaching_a_target(r: Draw, cf: bool) -> Item:
    who, v = r.who(), r.step("2.5", "3.3", "0.1")
    h = v * v / (2 * G)
    need = Fraction(round(h * 100) + (6 if cf else -6), 100)
    root = float(v * v - 2 * G * need)
    prompt = (
        f"To touch a target, a {who} must raise the centre of mass {fmt(need, 2)} m above its "
        f"take-off position. The take-off velocity is {fmt(v, 1)} m/s vertically and air resistance "
        "is negligible. Is the target reached? If so, how fast is the centre of mass rising there? "
        "If not, what take-off velocity is needed? Use g = 9.81 m/s²."
    )
    head = f"Maximum rise: {fmt(v, 1)}² / (2 × 9.81) = {fmt(h, 3)} m.\n"
    if cf:
        wanted = sqrt(float(2 * G * need))
        solution = head + (
            f"This is less than {fmt(need, 2)} m, so the centre of mass never gets that high.\n"
            f"Needed velocity: √(2 × 9.81 × {fmt(need, 2)}) = {fmt(wanted, 2)} m/s.\n\n"
            f"Conclusion: the target is not reached. At least {fmt(wanted, 2)} m/s is needed instead "
            f"of {fmt(v, 1)} m/s."
        )
        return Item(
            prompt,
            solution,
            (number("needed velocity", wanted, "m/s", 0.02),),
            "Not reached.",
            "Says it is reached.",
        )
    solution = head + (
        f"This is more than {fmt(need, 2)} m, so the target height is passed on the way up.\n"
        f"Speed there: v² = {fmt(v, 1)}² − 2 × 9.81 × {fmt(need, 2)} = {root:.2f} m²/s².\n"
        f"v = √({root:.2f}) = {sqrt(root):.2f} m/s.\n\n"
        f"Conclusion: the target is reached, with the centre of mass still rising at {sqrt(root):.2f} "
        "m/s."
    )
    return Item(
        prompt,
        solution,
        (number("speed at target", sqrt(root), "m/s", 0.03),),
        "Reached.",
        "Says it is not reached, or subtracts velocities linearly.",
    )


def standing_reference(r: Draw, cf: bool) -> Item:
    who, total, heel = r.who(), r.step("0.42", "0.60", "0.01"), r.step("0.08", "0.14", "0.01")
    rise = total - heel
    v, v_max = sqrt(float(2 * G * rise)), sqrt(float(2 * G * total))
    prompt = (
        f"Motion capture shows that a {who}'s centre of mass peaks {fmt(total, 2)} m above its height "
        "in quiet standing. The athlete left the ground on extended toes, so at take-off the centre "
        "of mass was already above its standing height"
        + (" by an amount that was not measured. " if cf else f" by {fmt(heel, 2)} m. ")
        + "What does this say about the vertical take-off velocity? Use g = 9.81 m/s² and ignore air "
        "resistance."
    )
    head = "Only the rise after take-off is ballistic: v² = 2·g·(peak height − take-off height).\n"
    if cf:
        solution = head + (
            f"The take-off height is above standing by an unknown amount, so the ballistic rise is "
            f"less than {fmt(total, 2)} m.\n"
            f"Limit: √(2 × 9.81 × {fmt(total, 2)}) = {fmt(v_max, 2)} m/s.\n\n"
            f"Conclusion: the take-off velocity is not determined, but it was below {fmt(v_max, 2)} "
            "m/s. The height at take-off is needed for a value."
        )
        return Item(
            prompt,
            solution,
            (number("upper limit", v_max, "m/s", 0.02),),
            "Only an upper limit.",
            "Presents the limit as the take-off velocity.",
        )
    solution = head + (
        f"Ballistic rise: {fmt(total, 2)} − {fmt(heel, 2)} = {fmt(rise, 2)} m.\n"
        f"v = √(2 × 9.81 × {fmt(rise, 2)}) = {fmt(v, 2)} m/s.\n\n"
        f"Conclusion: the take-off velocity was {fmt(v, 2)} m/s. Using the full {fmt(total, 2)} m "
        "would overestimate it, because part of that rise happened before take-off."
    )
    return Item(
        prompt,
        solution,
        (number("take-off velocity", v, "m/s", 0.02),),
        "Uses the rise after take-off.",
        "Uses the full height above standing.",
    )


def coefficient_units(r: Draw, cf: bool) -> Item:
    a, b, c = r.step("50", "65", "1"), r.step("40", "50", "1"), r.step("1800", "2200", "50")
    h, m = r.step("0.30", "0.50", "0.01"), r.step("60", "95", "1")
    x = h * 100
    p = a * x + b * m - c
    unit = "metres" if cf else "centimetres"
    coefficient = a * 100 if cf else a
    prompt = (
        f"A laboratory predicts peak power (W) from P = {coefficient}·h + {b}·m − {c}, where the "
        f"published coefficients require h in {unit} and m in kilograms. An athlete jumps "
        f"{fmt(h, 2)} m and has a mass of {m} kg. Calculate the prediction and explain what unit the "
        "first coefficient must have."
    )
    value = h if cf else x
    solution = (
        "Every term must be in watts, so the coefficient of h is in watts per unit of height, here "
        f"W per {'metre' if cf else 'centimetre'}.\n"
        + (
            "The height is already in metres and is used as it is.\n"
            if cf
            else f"The height must be converted: {fmt(h, 2)} × 100 = {fmt(x, 0)} cm.\n"
        )
        + f"P = {coefficient} × {fmt(value, 2 if cf else 0)} + {b} × {m} − {c} = {fmt(p, 0)} W.\n\n"
        f"Conclusion: the predicted peak power is {fmt(p, 0)} W. "
        + (
            "Entering the height in centimetres would inflate the first term 100-fold."
            if cf
            else f"Entering {fmt(h, 2)} without conversion would shrink the first term 100-fold."
        )
        + " It is a regression estimate, not a measured power."
    )
    return Item(
        prompt,
        solution,
        (number("power", p, "W"),),
        "h is used in metres as given." if cf else "h is converted to centimetres first.",
        "Uses the wrong unit for h.",
    )


def sum_of_terms(r: Draw, cf: bool) -> Item:
    who, v0, j, m = (
        r.who(),
        r.step("0.2", "0.8", "0.1"),
        r.step("90", "180", "5"),
        r.step("55", "90", "1"),
    )
    v = v0 + j / m
    formula = "v = v₀ + J/m" if cf else "v = v₀ + J·m"
    prompt = (
        f"Someone's code updates a {who}'s vertical velocity with {formula}, where v₀ = "
        f"{fmt(v0, 1)} m/s, the net impulse is J = {j} N·s and m = {m} kg. Use units to judge whether "
        "these terms can be added, and give the correct updated velocity."
    )
    solution = (
        "Only quantities with the same units can be added, so the second term must be in m/s.\n"
        "1 N·s = 1 kg·m/s.\n"
        + (
            "J/m has units (kg·m/s)/kg = m/s, which matches v₀. The sum is valid.\n"
            if cf
            else "J·m has units kg²·m/s, which does not match v₀. The sum is meaningless. Dividing by "
            "mass instead gives m/s.\n"
        )
        + f"v = {fmt(v0, 1)} + {j} / {m} = {fmt(v, 2)} m/s.\n\n"
        f"Conclusion: the code is {'dimensionally correct' if cf else 'wrong: it multiplies by mass where it must divide'}. "
        f"The updated velocity is {fmt(v, 2)} m/s."
    )
    return Item(
        prompt,
        solution,
        (number("velocity", v, "m/s", 0.02),),
        "Accepts J/m." if cf else "Rejects J·m.",
        "Wrong verdict on the code.",
    )


def work_or_impulse(r: Draw, cf: bool) -> Item:
    f, d, m = r.step("200", "500", "10"), r.step("0.4", "0.9", "0.1"), r.step("20", "60", "5")
    t = r.step("0.3", "0.6", "0.1")
    v = f * t / m if cf else sqrt(float(2 * f * d / m))
    given = f"for {fmt(t, 1)} s" if cf else f"over a distance of {fmt(d, 1)} m"
    prompt = (
        f"A {m} kg sled starts from rest on a nearly frictionless track and is pushed with a constant "
        f"net horizontal force of {f} N {given}. An assistant proposes v = √(2·F·x/m) and wants to put "
        f"{'the time' if cf else 'the distance'} in place of x. Do the units allow that? Find the "
        "final speed."
    )
    if cf:
        solution = (
            "For the root to be a speed, F·x/m must have units m²/s². F/m has units m/s², so x must "
            "be a length. With a time the result under the root has units m/s, and its root is not a "
            "speed.\n"
            "The proposal is the work–energy relation. For a force acting over a known time, use "
            "impulse: v = F·t/m.\n"
            f"v = {f} × {fmt(t, 1)} / {m} = {fmt(v, 2)} m/s.\n\n"
            f"Conclusion: the substitution is not allowed. The final speed is {fmt(v, 2)} m/s."
        )
    else:
        ratio = float(2 * f * d / m)
        solution = (
            "F·x/m has units (kg·m/s²)·m/kg = m²/s² when x is a distance, and the root is in m/s. The "
            "units fit, and work–energy gives the same relation: F·x = m·v²/2.\n"
            f"v² = 2 × {f} × {fmt(d, 1)} / {m} = {ratio:.2f} m²/s².\n"
            f"v = √({ratio:.2f}) = {fmt(v, 2)} m/s.\n\n"
            f"Conclusion: the substitution is allowed and the final speed is {fmt(v, 2)} m/s."
        )
    return Item(
        prompt,
        solution,
        (number("speed", v, "m/s", 0.03),),
        "Time is not allowed; uses impulse." if cf else "Distance is allowed; work–energy.",
        "Wrong verdict on the substitution.",
    )


def known_bias(r: Draw, cf: bool) -> Item:
    shown, bias, rest = (
        r.step("0.300", "0.420", "0.005"),
        r.step("0.015", "0.030", "0.001"),
        r.step("0.004", "0.009", "0.001"),
    )
    fixed = shown - bias
    prompt = (
        f"A jump mat displays {fmt(shown, 3)} m. A validation study found that "
        + (
            "another model of mat, from a different maker, "
            if cf
            else "this same mat, used with this protocol, "
        )
        + f"reads {fmt(bias, 3)} m too high on average, with remaining errors of at most "
        f"{fmt(rest, 3)} m either way once that is removed. What can be said about the true jump "
        "height?"
    )
    if cf:
        solution = (
            "A bias correction belongs to the device and protocol it was measured on. Another model "
            "may use a different sensor threshold and have a different bias, even one of opposite "
            "sign.\n"
            f"Subtracting {fmt(bias, 3)} m here would assume something that was never tested.\n\n"
            f"Conclusion: the only supported statement is that this mat displayed {fmt(shown, 3)} m. "
            "Neither a corrected value nor an error range is justified until this model is validated."
        )
        return Item(
            prompt,
            solution,
            (number("display", shown, "m", 5e-4),),
            "Correction does not transfer; no corrected value or range.",
            "Applies the other device's correction.",
        )
    solution = (
        "The mat reads high, so the average error is subtracted.\n"
        f"Corrected value: {fmt(shown, 3)} − {fmt(bias, 3)} = {fmt(fixed, 3)} m.\n"
        f"Lowest: {fmt(fixed, 3)} − {fmt(rest, 3)} = {fmt(fixed - rest, 3)} m.\n"
        f"Highest: {fmt(fixed, 3)} + {fmt(rest, 3)} = {fmt(fixed + rest, 3)} m.\n\n"
        f"Conclusion: the true height lies between {fmt(fixed - rest, 3)} m and "
        f"{fmt(fixed + rest, 3)} m, with {fmt(fixed, 3)} m as the corrected value. The display itself "
        "is outside this range."
    )
    return Item(
        prompt,
        solution,
        (number("low", fixed - rest, "m", 5e-4), number("high", fixed + rest, "m", 5e-4)),
        "Bias subtracted, residual range kept.",
        "Adds the bias or ignores the residual error.",
    )


def sensor_drift(r: Draw, cf: bool) -> Item:
    drift, minute = r.step("12", "30", "2"), r.step("10", "50", "10")
    reading = r.step("900", "1800", "20")
    part = drift * minute / 60
    prompt = (
        "An unloaded force sensor reads 0 N at the start of a 60-minute session and "
        f"+{drift} N at the end. "
        + (
            "Nothing is known about how the zero moved in between; it may have jumped at any moment. "
            if cf
            else "A log of the empty sensor shows that the zero moved at a steady rate throughout. "
        )
        + f"At minute {minute} an athlete's push reads {reading} N. Correct this reading for the drift "
        "as far as the evidence permits."
    )
    if cf:
        solution = (
            f"The zero was 0 N at the start and {drift} N at the end. A sudden jump before minute "
            f"{minute} would mean the whole {drift} N is in the reading. A jump after it would mean "
            "none is.\n"
            f"With full drift: {reading} − {drift} = {reading - drift} N.\n"
            f"With no drift yet: {reading} N.\n\n"
            f"Conclusion: a single corrected value is not justified. If the zero stayed between its "
            f"first and last values, the force was between {reading - drift} N and {reading} N. "
            "Spreading the drift evenly over time would be an assumption, not a finding."
        )
        return Item(
            prompt,
            solution,
            (number("low", reading - drift, "N", 0.5),),
            "Range only; no single correction.",
            "Applies a linear correction as fact.",
        )
    solution = (
        "The drift is steady, so the zero error grows in proportion to time.\n"
        f"Zero error at minute {minute}: {drift} × {minute} / 60 = {fmt(part, 1)} N.\n"
        f"Corrected force: {reading} − {fmt(part, 1)} = {fmt(reading - part, 1)} N.\n\n"
        f"Conclusion: the corrected force is {fmt(reading - part, 1)} N. Removing the full {drift} N "
        "would be too much, because that error was reached only at the end."
    )
    return Item(
        prompt,
        solution,
        (number("force", reading - part, "N", 0.6),),
        "Proportional correction.",
        "Subtracts the full drift.",
    )


def switch_latency(r: Draw, cf: bool) -> Item:
    t, lag = r.step("0.480", "0.600", "0.010"), r.step("0.010", "0.024", "0.002")
    true = t if cf else t - lag
    h, h_raw = G * true * true / 8, G * t * t / 8
    prompt = (
        f"A contact switch times a jump at {fmt(t, 3)} s of flight. Tests show that the switch "
        + (
            f"registers both loss of contact and return of contact {fmt(lag, 3)} s late. "
            if cf
            else f"registers loss of contact immediately but registers return of contact {fmt(lag, 3)} "
            "s late. "
        )
        + "Take-off and landing postures match and air resistance is negligible. What are the true "
        "flight time and the rise of the centre of mass? Use g = 9.81 m/s²."
    )
    if cf:
        solution = (
            "Flight time is landing time minus take-off time. The same delay is in both, so it "
            f"cancels: the true flight time is {fmt(t, 3)} s.\n"
            f"Rise: 9.81 × {fmt(t, 3)}² / 8 = {fmt(h, 3)} m.\n\n"
            f"Conclusion: flight time is {fmt(t, 3)} s and the rise is {fmt(h, 3)} m. No correction is "
            "needed, although each event is stamped late."
        )
    else:
        solution = (
            "Only the landing is stamped late, so the recorded flight is too long by the delay.\n"
            f"True flight time: {fmt(t, 3)} − {fmt(lag, 3)} = {fmt(true, 3)} s.\n"
            f"Rise: 9.81 × {fmt(true, 3)}² / 8 = {fmt(h, 3)} m.\n"
            f"Without correction it would be 9.81 × {fmt(t, 3)}² / 8 = {fmt(h_raw, 3)} m.\n\n"
            f"Conclusion: flight time was {fmt(true, 3)} s and the rise {fmt(h, 3)} m, not "
            f"{fmt(h_raw, 3)} m."
        )
    return Item(
        prompt,
        solution,
        (number("flight time", true, "s", 5e-4), number("rise", h, "m", 0.003)),
        "Equal delays cancel." if cf else "One-sided delay is removed.",
        "Corrects when the delay cancels, or fails to correct when it does not.",
    )


def percentage_bounds(r: Draw, cf: bool) -> Item:
    p = r.step("1", "3", "1")
    a = r.step("1200", "2000", "50")
    c = Fraction(round(a * p * 2 / 100)) + (Fraction(-10) if cf else Fraction(25))
    b = a + c
    ea, eb = a * p / 100, b * p / 100
    lo, hi = c - ea - eb, c + ea + eb
    prompt = (
        f"A dynamometer is accurate to within {p}% of the true torque-equivalent force, which here "
        f"may be taken as {p}% of each reading. A player scores {a} N, then {b} N after a training "
        "block. Errors in the two tests are unrelated. What are the largest and smallest true changes "
        "that fit, and is a gain demonstrated?"
    )
    solution = (
        f"First test: {p}% of {a} N is {fmt(ea, 1)} N.\n"
        f"Second test: {p}% of {b} N is {fmt(eb, 1)} N.\n"
        f"Observed change: {b} − {a} = {c} N.\n"
        f"Unrelated errors can act in opposite directions: {fmt(ea, 1)} + {fmt(eb, 1)} = "
        f"{fmt(ea + eb, 1)} N.\n"
        f"Smallest: {c} − {fmt(ea + eb, 1)} = {fmt(lo, 1)} N. Largest: {c} + {fmt(ea + eb, 1)} = "
        f"{fmt(hi, 1)} N.\n\n"
        + (
            f"Conclusion: true changes from {fmt(lo, 1)} N to {signed(hi, 1)} N fit the readings. A "
            "gain is not demonstrated, and neither is its absence."
            if cf
            else f"Conclusion: true changes from {signed(lo, 1)} N to {signed(hi, 1)} N fit the "
            "readings. All are gains, so a gain is demonstrated within the stated accuracy."
        )
    )
    return Item(
        prompt,
        solution,
        (number("smallest", lo, "N", 1.2), number("largest", hi, "N", 1.2)),
        "Gain not demonstrated." if cf else "Gain demonstrated.",
        "Applies the percentage to the change, or uses only one test's error.",
    )


def group_interval(r: Draw, cf: bool) -> Item:
    mean, sd = r.step("1.2", "2.0", "0.1"), r.step("2.4", "3.2", "0.2")
    n, crit = (Fraction(9), Fraction("2.31")) if cf else (Fraction(36), Fraction("2.03"))
    root = Fraction(3) if cf else Fraction(6)
    mean = min(mean, Fraction("1.7")) if cf else mean
    se = sd / root
    half = crit * se
    lo, hi = mean - half, mean + half
    prompt = (
        f"In a group of {n} athletes jump height changed by {signed(mean, 1)} cm on average, and the "
        f"individual changes have a standard deviation of {fmt(sd, 1)} cm. The two-sided 95% critical "
        f"value of t is {fmt(crit, 2)}. Construct the 95% confidence interval for the mean change. "
        "What does it say about the group, and does it describe each athlete?"
    )
    solution = (
        f"Standard error of the mean: {fmt(sd, 1)} / √({n}) = {fmt(se, 3)} cm.\n"
        f"Half-width: {fmt(crit, 2)} × {fmt(se, 3)} = {fmt(half, 3)} cm.\n"
        f"Interval: {fmt(mean, 1)} − {fmt(half, 3)} = {fmt(lo, 2)} cm to {fmt(mean, 1)} + "
        f"{fmt(half, 3)} = {fmt(hi, 2)} cm.\n\n"
        + (
            "Conclusion: the interval includes zero, so a mean change is not established with this "
            "sample. An increase of useful size also remains possible."
            if cf
            else "Conclusion: the interval excludes zero, so the mean of the group increased. It does "
            "not say why."
        )
        + f" It does not describe individuals: their changes spread with a standard deviation of "
        f"{fmt(sd, 1)} cm, so some may have declined."
    )
    return Item(
        prompt,
        solution,
        (number("low", lo, "cm", 0.04), number("high", hi, "cm", 0.04)),
        "Mean change not established; not about individuals."
        if cf
        else "Mean increase established; not about individuals.",
        "Uses SD instead of SE, or applies the interval to individuals.",
    )


def rounded_displays(r: Draw, cf: bool) -> Item:
    a = r.step("0.30", "0.42", "0.01")
    c = Fraction("0.01") if cf else r.step("0.02", "0.04", "0.01")
    b = a + c
    lo, hi = c - Fraction("0.01"), c + Fraction("0.01")
    prompt = (
        f"An app shows jump heights rounded to the nearest 0.01 m. It shows {fmt(a, 2)} m on Monday "
        f"and {fmt(b, 2)} m on Friday. Apart from rounding the app is exact. What range of true "
        "differences fits the two displays, and must Friday's jump have been clearly higher?"
    )
    solution = (
        "Rounding to 0.01 m can hide up to 0.005 m in each display.\n"
        f"Displayed difference: {fmt(b, 2)} − {fmt(a, 2)} = {fmt(c, 2)} m.\n"
        "Greatest combined rounding error: 0.005 + 0.005 = 0.010 m.\n"
        f"Range: {fmt(c, 2)} − 0.010 = {fmt(lo, 3)} m to {fmt(c, 2)} + 0.010 = {fmt(hi, 3)} m.\n\n"
        + (
            "Conclusion: the true difference may be practically nothing or almost 0.020 m. One step "
            "on the display does not show a clear improvement."
            if cf
            else f"Conclusion: yes. Friday's jump was higher by at least about {fmt(lo, 3)} m, whatever "
            "the rounding did."
        )
    )
    return Item(
        prompt,
        solution,
        (number("low", lo, "m", 5e-4), number("high", hi, "m", 5e-4)),
        "Not clearly higher." if cf else "Clearly higher.",
        "Ignores rounding of one display.",
    )


def bar_and_body(r: Draw, cf: bool) -> Item:
    m, bar = r.step("60", "95", "1"), r.step("40", "120", "5")
    total = Fraction(round((m + bar) * G))
    mass = total / G
    other = bar - 20
    prompt = (
        f"An athlete stands still on a scale with a loaded bar on the shoulders. The scale shows "
        f"{total} N in total. "
        + (
            f"The bar with its plates has a mass of {bar} kg. "
            if cf
            else "The load on the bar was not written down. "
        )
        + "What is the athlete's body mass? Use g = 9.81 m/s²."
    )
    head = (
        "Standing still, the scale carries the weight of athlete plus bar.\n"
        f"Total mass: {total} / 9.81 = {fmt(mass, 1)} kg.\n"
    )
    if cf:
        solution = head + (
            f"Body mass: {fmt(mass, 1)} − {bar} = {fmt(mass - bar, 1)} kg.\n\n"
            f"Conclusion: the athlete's body mass is {fmt(mass - bar, 1)} kg."
        )
        return Item(
            prompt,
            solution,
            (number("body mass", mass - bar, "kg", 0.3),),
            "Determined.",
            "Reports the total as body mass.",
        )
    solution = head + (
        f"This is one equation for two unknown masses. A {bar} kg bar would leave {fmt(mass, 1)} − "
        f"{bar} = {fmt(mass - bar, 1)} kg for the athlete, while a {other} kg bar would leave "
        f"{fmt(mass, 1)} − {other} = {fmt(mass - other, 1)} kg.\n\n"
        f"Conclusion: body mass cannot be determined. Only the sum of {fmt(mass, 1)} kg is known. "
        "Weighing the athlete or the bar alone would resolve it."
    )
    return Item(
        prompt,
        solution,
        (number("total mass", mass, "kg", 0.3),),
        "Not determined; only the sum is known.",
        "Gives a single body mass.",
    )


def lifting_power(r: Draw, cf: bool) -> Item:
    m, h, t = r.step("60", "140", "5"), r.step("0.40", "0.70", "0.05"), r.step("0.8", "2.0", "0.1")
    w = m * G * h
    prompt = (
        f"A {m} kg bar is lifted {fmt(h, 2)} m from rest to rest. "
        + (
            f"The lift takes {fmt(t, 1)} s. "
            if cf
            else "The duration of the lift is not on record. "
        )
        + "Work out the work done against gravity and the mean power of the lift, as far as these "
        "data allow. Use g = 9.81 m/s²."
    )
    head = f"Work against gravity: m·g·h = {m} × 9.81 × {fmt(h, 2)} = {fmt(w, 0)} J.\n"
    if cf:
        solution = head + (
            f"Mean power: {fmt(w, 0)} / {fmt(t, 1)} = {fmt(w / t, 0)} W.\n\n"
            f"Conclusion: the work is {fmt(w, 0)} J and the mean power {fmt(w / t, 0)} W. Peak power "
            "during the lift is not given by these data."
        )
        return Item(
            prompt,
            solution,
            (number("work", w, "J"), number("power", w / t, "W")),
            "Both determined; mean, not peak.",
            "Calls it peak power.",
        )
    solution = head + (
        "Mean power is work divided by time, and the time is missing.\n"
        f"In 1 s it would be {fmt(w, 0)} W, in 2 s it would be {fmt(w, 0)} / 2 = {fmt(w / 2, 0)} W. "
        "The work is the same in both.\n\n"
        f"Conclusion: the work is {fmt(w, 0)} J, but the mean power cannot be determined without the "
        "duration."
    )
    return Item(
        prompt,
        solution,
        (number("work", w, "J"),),
        "Work determined, power not.",
        "Gives a single power.",
    )


def sled_friction(r: Draw, cf: bool) -> Item:
    m, mu = r.step("60", "140", "10"), r.step("0.20", "0.45", "0.05")
    pull = Fraction(round(mu * m * G))
    mu2 = pull / (m * G)
    prompt = (
        f"An athlete drags a {m} kg sled over level turf with a horizontal rope force of {pull} N. "
        + (
            "The sled is speeding up, but its acceleration was not measured. "
            if cf
            else "The sled moves at constant speed. "
        )
        + "What is the coefficient of kinetic friction between sled and turf? Use g = 9.81 m/s²."
    )
    head = f"The normal force is {m} × 9.81 = {fmt(m * G, 1)} N on level ground.\n"
    if cf:
        solution = head + (
            "Newton's second law: pull − friction = m·a, with a greater than zero and unknown. "
            "Friction is therefore smaller than the pull by an unknown amount.\n"
            f"Limit: {pull} / {fmt(m * G, 1)} = {fmt(mu2, 3)}.\n\n"
            f"Conclusion: the coefficient is not determined. It must be less than {fmt(mu2, 3)}, the "
            "value it would have at constant speed. Measuring the acceleration would determine it."
        )
        return Item(
            prompt,
            solution,
            (number("upper limit", mu2, "", 0.006),),
            "Only an upper limit.",
            "Gives the limit as the coefficient.",
        )
    solution = head + (
        f"At constant speed the net force is zero, so friction equals the pull, {pull} N.\n"
        f"Coefficient: {pull} / {fmt(m * G, 1)} = {fmt(mu2, 3)}.\n\n"
        f"Conclusion: the coefficient of kinetic friction is {fmt(mu2, 3)}. It has no unit."
    )
    return Item(
        prompt,
        solution,
        (number("coefficient", mu2, "", 0.006),),
        "Determined at constant speed.",
        "Declines.",
    )


def bridged_devices(r: Draw, cf: bool) -> Item:
    who, a = r.who(), r.step("28.0", "36.0", "0.5")
    shift, spread = r.step("1.5", "3.0", "0.1"), r.step("0.5", "1.0", "0.1")
    c = spread + r.step("0.6", "1.8", "0.2")
    b = a + shift + c
    prompt = (
        f"A {who} scored {fmt(a, 1)} cm on system A last year and {fmt(b, 1)} cm on system B this "
        "year. In a bridging study "
        + (
            "with children jumping 10 to 18 cm, system B read "
            if cf
            else "with adult athletes jumping 20 to 50 cm under this protocol, system B read "
        )
        + f"{fmt(shift, 1)} cm higher than system A for the same jump, and individual differences "
        f"stayed within {fmt(spread, 1)} cm of that figure. All other error is negligible. What can "
        "be concluded about the change in jump height?"
    )
    raw = f"Raw difference: {fmt(b, 1)} − {fmt(a, 1)} = {fmt(b - a, 1)} cm. It mixes two systems.\n"
    if cf:
        solution = raw + (
            f"The {fmt(shift, 1)} cm bridge was measured in children at much lower heights. Nothing "
            f"shows that it holds for this athlete, whose jumps are near {fmt(a, 0)} cm. The offset "
            "between systems may change with height or movement.\n\n"
            "Conclusion: no change can be established. A bridging study in comparable athletes and "
            "over this range is needed before the two scores are compared."
        )
        return Item(
            prompt,
            solution,
            (number("raw", b - a, "cm", 0.06),),
            "Bridge does not cover this athlete or range; no change established.",
            "Applies the bridge outside its range.",
        )
    lo, hi = c - spread, c + spread
    solution = raw + (
        "The bridging study covers this population, range and protocol, so it can be used.\n"
        f"Change on a common scale: {fmt(b - a, 1)} − {fmt(shift, 1)} = {fmt(c, 1)} cm.\n"
        f"Range: {fmt(c, 1)} − {fmt(spread, 1)} = {fmt(lo, 1)} cm to {fmt(c, 1)} + {fmt(spread, 1)} = "
        f"{fmt(hi, 1)} cm.\n\n"
        f"Conclusion: jump height increased by {fmt(lo, 1)} to {fmt(hi, 1)} cm. The raw "
        f"{fmt(b - a, 1)} cm overstates this because system B reads higher."
    )
    return Item(
        prompt,
        solution,
        (number("low", lo, "cm", 0.06), number("high", hi, "cm", 0.06)),
        "Increase after bridging.",
        "Uses the raw difference or adds the shift.",
    )


def per_kilogram(r: Draw, cf: bool) -> Item:
    who, m1, drop = r.who(), r.step("75", "100", "1"), r.step("4", "8", "1")
    f1 = r.step("2200", "3200", "50")
    m2 = m1 if cf else m1 - drop
    f2 = f1 + r.step("150", "250", "50") if cf else f1
    q1, q2 = f1 / m1, f2 / m2
    prompt = (
        f"A {who} pulls {f1} N at a body mass of {m1} kg in autumn and {f2} N at {m2} kg in spring. "
        "Method and protocol are identical and measurement error is negligible. The report says that "
        "relative strength (N/kg) went up and that the athlete therefore produces more force. Check "
        "both statements."
    )
    solution = (
        f"Autumn: {f1} / {m1} = {fmt(q1, 1)} N/kg.\n"
        f"Spring: {f2} / {m2} = {fmt(q2, 1)} N/kg.\n"
        f"Change in force: {f2} − {f1} = {f2 - f1} N.\n\n"
        + (
            "Conclusion: both statements are right. Body mass did not change, so the higher ratio "
            f"comes entirely from {f2 - f1} N more force."
            if cf
            else "Conclusion: the first statement is right and the second is wrong. Force is unchanged. "
            f"The ratio rose only because body mass fell by {drop} kg. That may help in jumping or "
            "climbing, but it is not greater force production."
        )
    )
    return Item(
        prompt,
        solution,
        (number("autumn", q1, "N/kg", 0.15), number("spring", q2, "N/kg", 0.15)),
        "Both statements right." if cf else "Ratio up, force unchanged.",
        "Accepts more force when it is unchanged, or rejects a real increase.",
    )


def filter_settings(r: Draw, cf: bool) -> Item:
    a, extra = r.step("5200", "6800", "100"), r.step("300", "700", "50")
    same = a - r.step("50", "150", "50")
    b = a + extra
    prompt = (
        f"Peak rate of force development was {a} N/s in the first test, processed with a 10 Hz "
        f"low-pass filter, and {b} N/s in the second, processed with a 50 Hz filter. "
        + (
            f"The raw signal of the second test was then reprocessed at 10 Hz and gave {same} N/s. "
            if cf
            else "The raw signals were deleted. "
        )
        + "Repeat tests with identical processing agree within 200 N/s. Did explosive force "
        "production improve?"
    )
    if cf:
        d = same - a
        solution = (
            f"The first comparison, {b} − {a} = {extra} N/s, mixes two filters. A 50 Hz filter keeps "
            "sharper slopes and so tends to give higher peak rates.\n"
            f"With the same 10 Hz filter: {same} − {a} = {fmt(d, 0)} N/s.\n"
            "That is within the 200 N/s seen between repeated tests.\n\n"
            "Conclusion: no improvement is shown. The apparent rise came from the processing. The "
            f"like-for-like difference of {fmt(d, 0)} N/s is too small to interpret in either direction."
        )
        return Item(
            prompt,
            solution,
            (number("like-for-like", d, "N/s", 1),),
            "No improvement shown once processing matches.",
            "Accepts the raw rise.",
        )
    solution = (
        f"Recorded difference: {b} − {a} = {extra} N/s.\n"
        "A 50 Hz filter keeps sharper slopes than a 10 Hz filter, so it tends to give a higher peak "
        "rate from the very same signal. The 200 N/s agreement applies to identical processing only.\n\n"
        "Conclusion: this cannot be decided. The two values are not comparable, and without raw "
        "signals they cannot be reprocessed to match."
    )
    return Item(
        prompt,
        solution,
        (number("difference", extra, "N/s", 1),),
        "Cannot be decided; processing differs.",
        "Accepts the rise because it exceeds 200 N/s.",
    )


def chosen_or_assigned_dose(r: Draw, cf: bool) -> Item:
    slope, low, high = r.step("0.6", "1.2", "0.1"), r.step("1", "2", "1"), r.step("4", "5", "1")
    diff = slope * (high - low)
    prompt = (
        f"Among 90 athletes, those doing more weekly plyometric sessions gained more: about "
        f"{fmt(slope, 1)} cm of jump height per additional session. "
        + (
            "The number of sessions was allocated at random and all athletes complied. "
            if cf
            else "Athletes chose their own number of sessions. "
        )
        + f"What difference in gain does this trend describe between {low} and {high} sessions, and "
        f"would moving an athlete from {low} to {high} sessions be expected to produce it?"
    )
    head = f"Difference described by the trend: {fmt(slope, 1)} × ({high} − {low}) = {fmt(diff, 1)} cm.\n"
    if cf:
        solution = head + (
            "Random allocation means that motivation, age and other training do not differ "
            "systematically between doses.\n\n"
            f"Conclusion: yes, on average about {fmt(diff, 1)} cm more gain is expected in athletes "
            "like these, within the range of doses studied. An individual may respond more or less, "
            "and the uncertainty of the slope is not given."
        )
        return Item(
            prompt,
            solution,
            (number("difference", diff, "cm", 0.05),),
            "Causal expectation supported on average.",
            "Denies causal support despite random allocation.",
        )
    solution = head + (
        "The athletes chose their dose. Those who chose more may have been more motivated, healthier or "
        "doing other training as well, and any of these could raise the gain.\n\n"
        f"Conclusion: the {fmt(diff, 1)} cm describes a difference between groups of athletes. It is "
        "not the expected result of changing one athlete's dose, because the effect of the sessions "
        "is not separated from the reasons for choosing them."
    )
    return Item(
        prompt,
        solution,
        (number("difference", diff, "cm", 0.05),),
        "Association only; not an expected effect.",
        "Promises the gain from changing the dose.",
    )


def null_result(r: Draw, cf: bool) -> Item:
    est, useful = r.step("0.2", "0.5", "0.1"), Fraction(2)
    half = r.step("0.8", "1.2", "0.1") if cf else r.step("2.4", "3.4", "0.2")
    lo, hi = est - half, est + half
    prompt = (
        f"A randomised trial compares a new recovery routine with rest. The difference in jump-height "
        f"change is {signed(est, 1)} cm, with a 95% interval of ±{fmt(half, 1)} cm. Before the trial a "
        f"benefit of {fmt(useful, 1)} cm was defined as the smallest worth having. The authors write "
        "that the routine has no worthwhile effect. Do the data support that?"
    )
    solution = (
        f"Interval: {fmt(est, 1)} − {fmt(half, 1)} = {fmt(lo, 1)} cm to {fmt(est, 1)} + {fmt(half, 1)} "
        f"= {fmt(hi, 1)} cm.\n"
        "It includes zero, so an effect is not detected. The authors claim more: that a worthwhile "
        f"benefit is ruled out. For that, the interval must stay below {fmt(useful, 1)} cm.\n\n"
        + (
            f"Conclusion: yes. The upper limit of {fmt(hi, 1)} cm is below {fmt(useful, 1)} cm, so a "
            "worthwhile benefit is unlikely in athletes like these. A small effect is still possible."
            if cf
            else f"Conclusion: no. The upper limit of {fmt(hi, 1)} cm is above {fmt(useful, 1)} cm, so "
            "a worthwhile benefit remains possible, and so does harm. The trial is inconclusive, not "
            "negative."
        )
    )
    return Item(
        prompt,
        solution,
        (number("low", lo, "cm", 0.05), number("high", hi, "cm", 0.05)),
        "Supported: worthwhile benefit excluded." if cf else "Not supported: inconclusive.",
        "Decides from the inclusion of zero alone.",
    )


FAMILIES_B: dict[str, tuple[int, Family]] = {
    "vest-loading": (1, vest_loading),
    "impulse-to-mean-force": (1, impulse_to_mean_force),
    "position-during-flight": (2, position_during_flight),
    "reaching-a-target": (2, reaching_a_target),
    "standing-reference": (2, standing_reference),
    "coefficient-units": (3, coefficient_units),
    "sum-of-terms": (3, sum_of_terms),
    "work-or-impulse": (3, work_or_impulse),
    "known-bias": (4, known_bias),
    "sensor-drift": (4, sensor_drift),
    "switch-latency": (4, switch_latency),
    "percentage-bounds": (5, percentage_bounds),
    "group-interval": (5, group_interval),
    "rounded-displays": (5, rounded_displays),
    "bar-and-body": (6, bar_and_body),
    "lifting-power": (6, lifting_power),
    "sled-friction": (6, sled_friction),
    "bridged-devices": (7, bridged_devices),
    "per-kilogram": (7, per_kilogram),
    "filter-settings": (7, filter_settings),
    "chosen-or-assigned-dose": (8, chosen_or_assigned_dose),
    "null-result": (8, null_result),
}
