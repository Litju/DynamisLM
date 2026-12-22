# ruff: noqa: E501, RUF001 - scientific text uses the typographic minus and multiplication signs
"""Sixteen held-out structural families, two per domain. Never used for training."""

from __future__ import annotations

from fractions import Fraction
from math import pi, sqrt

from projects.reason.conversation.core import Draw, Family, G, Item, Number, fmt, number, signed


def target_mean_force(r: Draw, cf: bool) -> Item:
    who, m = r.who(), r.step("58", "98", "1")
    down, up, t = (
        r.step("0.8", "1.4", "0.1"),
        r.step("2.3", "2.9", "0.1"),
        r.step("0.22", "0.34", "0.02"),
    )
    start = Fraction(0) if cf else -down
    dv = up - start
    net, weight = m * dv / t, m * G
    force = net + weight
    state = "is held still in a deep squat" if cf else f"is moving down at {fmt(down, 1)} m/s"
    prompt = (
        f"A {who} ({m} kg) {state} when the upward push begins. The push lasts {fmt(t, 2)} s and "
        f"must end with the centre of mass rising at {fmt(up, 1)} m/s. What average vertical force "
        "must the ground supply during the push, in newtons and as a multiple of body weight? Use "
        "g = 9.81 m/s²."
    )
    solution = (
        f"With up positive the velocity changes from {fmt(start, 1)} to {fmt(up, 1)} m/s.\n"
        f"Δv = {fmt(up, 1)} − ({fmt(start, 1)}) = {fmt(dv, 1)} m/s.\n"
        f"Mean net force: m·Δv/t = {m} × {fmt(dv, 1)} / {fmt(t, 2)} = {fmt(net, 0)} N.\n"
        f"Body weight: {m} × 9.81 = {fmt(weight, 0)} N. The ground must supply both.\n"
        f"Ground force: {fmt(net, 0)} + {fmt(weight, 0)} = {fmt(force, 0)} N.\n"
        f"Ratio: {fmt(force, 0)} / {fmt(weight, 0)} = {fmt(force / weight, 2)}.\n\n"
        f"Conclusion: the average ground force must be {fmt(force, 0)} N, or "
        f"{fmt(force / weight, 2)} times body weight."
    )
    return Item(
        prompt,
        solution,
        (number("mean ground force", force, "N"), number("body weights", force / weight, "", 0.03)),
        "Uses the full signed velocity change and adds body weight to the net force.",
        "Omits body weight, or uses the wrong sign for the starting velocity.",
    )


def step_with_drag(r: Draw, cf: bool) -> Item:
    m = r.step("66", "90", "2")
    brake, push = r.step("8", "14", "1"), r.step("22", "30", "1")
    drag, tc, tf = (
        r.step("20", "36", "2"),
        r.step("0.10", "0.13", "0.01"),
        r.step("0.11", "0.14", "0.01"),
    )
    contact = push - brake - drag * tc
    whole = contact - drag * tf
    prompt = (
        f"A {m} kg sprinter runs forward. During one ground contact lasting {fmt(tc, 2)} s the "
        f"horizontal ground impulses are {brake} N·s backward (braking) and {push} N·s forward "
        f"(propulsion). Air resistance averages {drag} N backward throughout the whole step. The "
        + (
            "duration of the flight phase that completes the step was not recorded. "
            if cf
            else f"flight phase that completes the step lasts {fmt(tf, 2)} s. "
        )
        + "By how much does the forward velocity change from touchdown to the next touchdown? If "
        "the data do not settle that, give the closest change they do settle."
    )
    head = (
        "Forward is positive. Ground force and air resistance both change horizontal momentum.\n"
        f"Drag impulse in contact: {drag} × {fmt(tc, 2)} = {fmt(drag * tc, 2)} N·s backward.\n"
        f"Net impulse in contact: {push} − {brake} − {fmt(drag * tc, 2)} = {fmt(contact, 2)} N·s.\n"
    )
    if cf:
        solution = (
            head + f"Change over contact: {fmt(contact, 2)} / {m} = {fmt(contact / m, 3)} m/s.\n"
            "In flight only drag acts, and its impulse is drag × flight time. That time is "
            "missing.\n\n"
            "Conclusion: the change over the whole step is not determined. The change over ground "
            f"contact is {signed(contact / m, 3)} m/s, and the whole-step change is smaller than "
            "this because drag keeps slowing the runner in flight."
        )
        value, label = contact / m, "contact velocity change"
        conclusion = "Whole-step change not determined; gives the contact-phase change including drag in contact."
    else:
        solution = (
            head
            + f"Drag impulse in flight: {drag} × {fmt(tf, 2)} = {fmt(drag * tf, 2)} N·s backward.\n"
            f"Net impulse over the step: {fmt(contact, 2)} − {fmt(drag * tf, 2)} = {fmt(whole, 2)} N·s.\n"
            f"Velocity change: {fmt(whole, 2)} / {m} = {fmt(whole / m, 3)} m/s.\n\n"
            f"Conclusion: the runner's forward velocity changes by {signed(whole / m, 3)} m/s over the step."
        )
        value, label = whole / m, "step velocity change"
        conclusion = "Includes drag in both contact and flight."
    return Item(
        prompt,
        solution,
        (number(label, value, "m/s", 0.003),),
        conclusion,
        "Ignores drag, omits drag in one determined phase, or invents a flight time.",
    )


def uneven_landing(r: Draw, cf: bool) -> Item:
    who, d, t = r.who(), r.step("0.20", "0.40", "0.05"), r.step("0.44", "0.56", "0.02")
    height = -d if cf else d
    half, tilt = G * t / 2, height / t
    v = half + tilt
    rise = v * v / (2 * G)
    place = (
        f"lands in a pit whose surface is {fmt(d, 2)} m below the take-off surface"
        if cf
        else f"lands on a box whose surface is {fmt(d, 2)} m above the take-off surface"
    )
    prompt = (
        f"A {who} jumps from the floor and {place}. Contact sensors give {fmt(t, 2)} s in the air. "
        "Body posture is the same at take-off and landing and air resistance is negligible. "
        "How fast was the vertical take-off, and how far did the centre of mass climb from there to "
        "its highest point? Use g = 9.81 m/s²."
    )
    sign = "−" if cf else "+"
    solution = (
        "Ascent and descent do not take equal times here, so g·T²/8 does not apply. Use the full "
        f"displacement equation: Δy = v·T − g·T²/2 with Δy = {signed(height, 2)} m.\n"
        "Solve for the take-off velocity: v = Δy/T + g·T/2.\n"
        f"Δy/T = {fmt(height, 2)} / {fmt(t, 2)} = {fmt(tilt, 3)} m/s.\n"
        f"g·T/2 = 9.81 × {fmt(t, 2)} / 2 = {fmt(half, 3)} m/s.\n"
        f"v = {fmt(half, 3)} {sign} {fmt(abs(tilt), 3)} = {fmt(v, 2)} m/s.\n"
        f"Rise: {fmt(v, 3)}² / (2 × 9.81) = {fmt(rise, 3)} m.\n\n"
        f"Conclusion: take-off velocity is {fmt(v, 2)} m/s and the centre of mass rises "
        f"{fmt(rise, 3)} m above its take-off position."
    )
    return Item(
        prompt,
        solution,
        (number("take-off velocity", v, "m/s", 0.02), number("rise", rise, "m", 0.006)),
        "Uses the displacement equation with the correct sign of the landing height.",
        "Uses g·T²/8 or halves the flight time, or gives the landing height the wrong sign.",
    )


def time_near_apex(r: Draw, cf: bool) -> Item:
    who, t = r.who(), r.step("0.48", "0.64", "0.02")
    fraction = Fraction(64, 100) if cf else Fraction(75, 100)
    root = Fraction(3, 5) if cf else Fraction(1, 2)
    part = root * t
    prompt = (
        f"A {who}'s jump has a flight time of {fmt(t, 2)} s, with equal take-off and landing "
        "heights and no air resistance. For how long is the centre of mass higher than "
        f"{int(fraction * 100)}% of its maximum rise, and what percentage of the flight is that?"
    )
    solution = (
        "Measure time from the apex. Falling from rest at the apex, the drop after time s is "
        "g·s²/2, and half the flight gives the full rise H = g·(T/2)²/2.\n"
        f"Being above {int(fraction * 100)}% of H means a drop of less than "
        f"{fmt(1 - fraction, 2)}·H, so s is less than √({fmt(1 - fraction, 2)}) of the half-flight.\n"
        f"√({fmt(1 - fraction, 2)}) = {fmt(root, 2)}.\n"
        "This holds on both sides of the apex, so the same fraction applies to the whole flight.\n"
        f"Time: {fmt(root, 2)} × {fmt(t, 2)} = {fmt(part, 3)} s.\n\n"
        f"Conclusion: the centre of mass is above that level for {fmt(part, 3)} s, which is "
        f"{int(root * 100)}% of the flight. Time is not proportional to height because the body "
        "moves slowly near the apex."
    )
    return Item(
        prompt,
        solution,
        (number("time", part, "s", 0.004), number("percent", root * 100, "%", 1.0)),
        "Square-root relation between drop and time about the apex.",
        "Assumes time is proportional to height.",
    )


def oscillation_period(r: Draw, cf: bool) -> Item:
    m, k = r.step("60", "90", "2"), r.step("16", "32", "1") * 1000
    period = 2 * pi * sqrt(m / k)
    formula = "T = 2π·√(k/m)" if cf else "T = 2π·√(m/k)"
    ratio = float(m / k)
    prompt = (
        f"Hopping is modelled as a {m} kg mass on a spring of vertical stiffness k = {int(k)} N/m. "
        f"A student writes the natural period as {formula}. Decide from units whether this can be "
        "a period, and give the correct natural period in seconds."
    )
    solution = (
        "Units: 1 N/m = 1 kg/s².\n"
        + (
            "k/m has units (kg/s²)/kg = 1/s², and its square root has units 1/s. That is a rate, "
            "not a time, so the student's expression cannot be a period. The ratio is upside down.\n"
            if cf
            else "m/k has units kg/(kg/s²) = s², and its square root has units s. The expression "
            "has the units of a time, as a period must.\n"
        )
        + "The equation of motion m·a = −k·x gives the period 2π·√(m/k).\n"
        f"m/k = {m} / {int(k)} = {ratio:.6f} s².\n"
        f"√({ratio:.6f}) = {sqrt(ratio):.4f} s.\n"
        f"T = 2 × 3.1416 × {sqrt(ratio):.4f} = {fmt(period, 3)} s.\n\n"
        + (
            f"Conclusion: the student's formula is rejected. The correct period is {fmt(period, 3)} s."
            if cf
            else f"Conclusion: the student's formula is acceptable and the period is {fmt(period, 3)} s."
        )
    )
    return Item(
        prompt,
        solution,
        (number("period", period, "s", 0.004),),
        "Rejects √(k/m): units 1/s." if cf else "Accepts √(m/k): units s.",
        "Wrong verdict on the formula.",
    )


def index_units(r: Draw, cf: bool) -> Item:
    tc = r.step("0.180", "0.260", "0.005")
    if cf:
        tf = r.step("0.460", "0.560", "0.010")
        value = tf / tc
        prompt = (
            f"A rebound index is defined as flight time divided by contact time. For one drop jump "
            f"these are {fmt(tf, 3)} s and {fmt(tc, 3)} s. A second laboratory enters both times in "
            "milliseconds. What are the units of the index, what value does each laboratory get, "
            "and is the index a speed?"
        )
        solution = (
            "Dividing a time by a time cancels the unit, so the index is dimensionless.\n"
            f"In seconds: {fmt(tf, 3)} / {fmt(tc, 3)} = {fmt(value, 2)}.\n"
            f"In milliseconds: {int(tf * 1000)} / {int(tc * 1000)} = {fmt(value, 2)}.\n\n"
            f"Conclusion: both laboratories get {fmt(value, 2)} because the common factor of 1000 "
            "cancels. The index has no unit and is not a speed."
        )
        numbers: tuple[Number, ...] = (number("index", value, "", 0.02),)
        conclusion = "Dimensionless; both get the same value; not a speed."
        bad = "Says the values differ or that it has units."
    else:
        h = r.step("0.28", "0.42", "0.01")
        value = h / tc
        prompt = (
            f"A rebound index is defined as jump height divided by contact time. For one drop jump "
            f"these are {fmt(h, 2)} m and {fmt(tc, 3)} s. A second laboratory enters the height in "
            "centimetres and the time in seconds. What are the units of the index, what value does "
            "each laboratory get, and does the first value mean that something moved at that speed?"
        )
        solution = (
            "Dividing a length by a time leaves m/s in the first laboratory and cm/s in the second.\n"
            f"In metres: {fmt(h, 2)} / {fmt(tc, 3)} = {fmt(value, 2)} m/s.\n"
            f"In centimetres: {int(h * 100)} / {fmt(tc, 3)} = {fmt(value * 100, 0)} cm/s.\n\n"
            f"Conclusion: the numbers {fmt(value, 2)} and {fmt(value * 100, 0)} describe the same "
            "jump in different units, so the unit must be reported. The index has the dimension of "
            "speed, but no body moved at that speed. The height was gained in flight, not during "
            "the contact time."
        )
        numbers = (
            number("index m/s", value, "m/s", 0.02),
            number("index cm/s", value * 100, "", 2.0),
        )
        conclusion = "Units m/s versus cm/s, values differ by 100; has speed dimension but is no actual speed."
        bad = "Says it is dimensionless, or that it is the athlete's actual velocity."
    return Item(prompt, solution, numbers, conclusion, bad)


def single_check_load(r: Draw, cf: bool) -> Item:
    error, reading = r.step("20", "50", "5"), r.step("2000", "3000", "100")
    gain = Fraction(1000) / (1000 + error)
    scaled, shifted = reading * gain, reading - error
    prompt = (
        f"A force plate is checked with one known static load of 1000 N and displays {1000 + error} "
        "N. "
        + (
            "With nothing on it, it displays exactly 0 N. "
            if cf
            else "Its empty-plate display was not recorded. "
        )
        + "The plate is linear, so display = gain × force + offset. Later an athlete's peak shows "
        f"as {reading} N. What was the true peak force? If one value cannot be justified, show the "
        "values implied by a pure gain error and by a pure offset error."
    )
    if cf:
        solution = (
            "A straight line has two unknowns, gain and offset, and there are two checks. The empty "
            "plate reads 0 N, so the offset is zero and the whole error is gain.\n"
            f"Gain: {1000 + error} / 1000 = {fmt(1 / gain, 3)}.\n"
            f"True peak: {reading} / {fmt(1 / gain, 3)} = {fmt(scaled, 0)} N.\n\n"
            f"Conclusion: the true peak was {fmt(scaled, 0)} N. Subtracting {error} N would be "
            "wrong because a gain error grows with the load."
        )
        return Item(
            prompt,
            solution,
            (number("true peak", scaled, "N", 3),),
            "Gain error identified because zero reads zero; single corrected value.",
            "Subtracts the 1000 N error as a constant.",
        )
    solution = (
        "A straight line has two unknowns, gain and offset, but there is only one check. Many "
        f"gain–offset pairs turn 1000 N into {1000 + error} N.\n"
        f"Pure gain: gain = {1000 + error} / 1000 = {fmt(1 / gain, 3)}, so the peak is {reading} / "
        f"{fmt(1 / gain, 3)} = {fmt(scaled, 0)} N.\n"
        f"Pure offset: the peak is {reading} − {error} = {shifted} N.\n\n"
        f"Conclusion: the true peak is not determined. The two pure cases give {fmt(scaled, 0)} N "
        f"and {shifted} N, and a mixture of errors gives other values. An empty-plate reading or a "
        "second known load is needed."
    )
    return Item(
        prompt,
        solution,
        (number("pure gain value", scaled, "N", 3), number("pure offset value", shifted, "N", 0.5)),
        "Not determined from one check; both pure cases shown.",
        "Presents one corrected value as the answer.",
    )


def misplaced_gates(r: Draw, cf: bool) -> Item:
    true, t1 = r.step("9.60", "9.80", "0.05"), r.step("1.24", "1.36", "0.02")
    t2 = t1 - r.step("0.03", "0.06", "0.01")
    v1, v2 = true / t1, (Fraction(10) if cf else true) / t2
    change = (v2 / v1 - 1) * 100
    reported = (t1 / t2 - 1) * 100
    prompt = (
        "Timing gates for a flying sprint are recorded as 10.00 m apart, and speeds are calculated "
        f"from that. The times are {fmt(t1, 2)} s in the first session and {fmt(t2, 2)} s in the "
        f"second. A tape measure later shows the gates stood {fmt(true, 2)} m apart "
        + (
            "in the first session only; in the second they were exactly 10.00 m apart. "
            if cf
            else "in both sessions. "
        )
        + "Give the corrected speed for each session and the corrected percentage change in speed. "
        "Was the originally reported percentage change wrong?"
    )
    solution = (
        "Speed is true distance divided by time.\n"
        f"Session 1: {fmt(true, 2)} / {fmt(t1, 2)} = {fmt(v1, 3)} m/s.\n"
        f"Session 2: {'10.00' if cf else fmt(true, 2)} / {fmt(t2, 2)} = {fmt(v2, 3)} m/s.\n"
        f"Corrected change: ({fmt(v2, 3)} − {fmt(v1, 3)}) / {fmt(v1, 3)} × 100 = {fmt(change, 1)}%.\n"
        f"Originally reported: 10 m cancels, giving ({fmt(t1, 2)} / {fmt(t2, 2)} − 1) × 100 = "
        f"{fmt(reported, 1)}%.\n\n"
        + (
            f"Conclusion: the speeds are {fmt(v1, 2)} and {fmt(v2, 2)} m/s. The reported change was "
            f"wrong: it should be {fmt(change, 1)}%, not {fmt(reported, 1)}%, because the distance "
            "error affected one session only and does not cancel."
            if cf
            else f"Conclusion: the speeds are {fmt(v1, 2)} and {fmt(v2, 2)} m/s, both lower than "
            f"reported. The percentage change of {fmt(change, 1)}% was already right, because the "
            "same distance factor appears in both speeds and cancels in their ratio."
        )
    )
    return Item(
        prompt,
        solution,
        (
            number("speed 1", v1, "m/s", 0.02),
            number("speed 2", v2, "m/s", 0.02),
            number("percent change", change, "%", 0.15),
        ),
        "Reported percentage change was wrong."
        if cf
        else "Speeds were wrong but the percentage change was right.",
        "Wrong verdict on the originally reported percentage change.",
    )


def equivalence_margin(r: Draw, cf: bool) -> Item:
    who, margin = r.who(), r.step("60", "90", "5")
    b = r.step("12", "18", "1") if not cf else margin / 2 + r.step("5", "10", "1")
    b = Fraction(int(b))
    change = r.step("8", "16", "2")
    first = r.step("1800", "2600", "20")
    lo, hi = change - 2 * b, change + 2 * b
    prompt = (
        f"A {who}'s peak force is {first} N before and {first + change} N after two weeks without "
        f"training. Each reading is within {b} N of its true value. Before testing, the staff "
        f"declared that changes smaller than {margin} N in either direction do not matter. A report "
        "says that force was maintained. Is that supported, unsupported, or contradicted?"
    )
    solution = (
        f"Observed change: {first + change} − {first} = {change} N.\n"
        f"The two reading errors can add: {b} + {b} = {2 * b} N.\n"
        f"Range of true changes: {change} − {2 * b} = {fmt(lo, 0)} N up to {change} + {2 * b} = {hi} N.\n"
        f"To support 'maintained', this whole range must lie between −{margin} N and +{margin} N.\n\n"
        + (
            f"Conclusion: unsupported. The range reaches past {margin} N, so a change that matters is "
            "still possible. It is not contradicted either, because changes near zero are also "
            "possible. The test is not precise enough to decide."
            if cf
            else "Conclusion: supported. Every possible true change is smaller than the declared "
            "margin. This is stronger than failing to detect a change. It does not mean the change "
            "was exactly zero."
        )
    )
    return Item(
        prompt,
        solution,
        (number("lower", lo, "N", 0.5), number("upper", hi, "N", 0.5)),
        "Unsupported (inconclusive), not contradicted."
        if cf
        else "Supported: whole interval inside the margin.",
        "Judges only the observed change or whether zero is included.",
    )


def averaged_trials(r: Draw, cf: bool) -> Item:
    s, n = r.step("1.6", "2.4", "0.2"), r.step("4", "9", "5")
    d = r.step("0.8", "1.2", "0.1") if cf else Fraction(0)
    var = float(d * d + s * s / n)
    sem = sqrt(var)
    mdc = 1.96 * sqrt(2) * sem
    naive = 1.96 * sqrt(2) * float(s) / sqrt(n)
    observed = round(mdc - 0.3 if cf else mdc + 0.4, 1)
    prompt = (
        f"On each test day an athlete performs {n} jumps and the day's score is their mean. "
        f"Jump-to-jump noise has a standard deviation of {fmt(s, 1)} cm and is independent between "
        "jumps. "
        + (
            f"The athlete's true level also fluctuates from day to day with a standard deviation of "
            f"{fmt(d, 1)} cm, shared by all jumps of the same day. "
            if cf
            else "The athlete's level does not otherwise fluctuate from day to day. "
        )
        + f"The score rises by {observed:.1f} cm between two test days. What is the 95% minimal "
        "detectable change for two such day scores, and does this rise exceed it?"
    )
    mean_sd = float(s) / sqrt(n)
    solution = (
        f"Averaging reduces only the independent jump noise: {fmt(s, 1)} / √({n}) = {fmt(mean_sd, 3)} cm.\n"
        + (
            "The day-to-day part is common to every jump of the day, so averaging does not reduce "
            "it. Variances add.\n"
            f"SD of a day score: √({fmt(d, 1)}² + {fmt(mean_sd, 3)}²) = {fmt(sem, 3)} cm.\n"
            if cf
            else f"This is the whole noise of a day score: {fmt(sem, 3)} cm.\n"
        )
        + f"SD of a difference between two days: √(2) × {fmt(sem, 3)} = {fmt(sqrt(2) * sem, 3)} cm.\n"
        f"95% minimal detectable change: 1.96 × {fmt(sqrt(2) * sem, 3)} = {fmt(mdc, 2)} cm.\n\n"
        + (
            f"Conclusion: the rise of {observed:.1f} cm is below {fmt(mdc, 2)} cm, so it is not "
            "detected as a change beyond normal fluctuation. Ignoring the day-to-day part would give "
            f"{fmt(naive, 2)} cm, which is too small a threshold."
            if cf
            else f"Conclusion: the rise of {observed:.1f} cm exceeds {fmt(mdc, 2)} cm, so a change "
            "beyond measurement noise is detected at the 95% level."
        )
    )
    return Item(
        prompt,
        solution,
        (number("MDC95", mdc, "cm", 0.06),),
        "Below the MDC: not detected; day variance is not averaged out."
        if cf
        else "Above the MDC: detected.",
        "Averages the shared day component, omits √n or omits √2.",
    )


def spring_and_preload(r: Draw, cf: bool) -> Item:
    k, f0 = r.step("400", "900", "50"), r.step("30", "80", "5")
    x1, x2, x3 = Fraction("0.10"), Fraction("0.10") if cf else Fraction("0.30"), Fraction("0.50")
    f1, f2, f3 = f0 + k * x1, f0 + k * x2, f0 + k * x3
    prompt = (
        "A resistance band attached to a preloaded handle follows F = F₀ + k·x within its working "
        f"range (x up to 0.60 m), with F₀ and k unknown and measurement error negligible. At x = 0.10 m the force is {fmt(f1, 0)} N. "
        f"A second measurement at x = {fmt(x2, 2)} m gives {fmt(f2, 0)} N. Predict the force at "
        "x = 0.50 m, or explain why the measurements do not allow it."
    )
    if cf:
        a = Fraction(int(f1 / 2))
        k1, k2 = f1 / x1, (f1 - a) / x1
        p1, p2 = f1 / x1 * x3, a + k2 * x3
        solution = (
            "Two unknowns need measurements at two different extensions. The second measurement "
            "repeats the first extension, so it confirms the reading but adds no new equation.\n"
            f"One line through the point: F₀ = 0 and k = {fmt(f1, 0)} / 0.10 = {fmt(k1, 0)} N/m, "
            f"which predicts {fmt(k1, 0)} × 0.50 = {fmt(p1, 0)} N.\n"
            f"Another: F₀ = {a} N and k = ({fmt(f1, 0)} − {a}) / 0.10 = {fmt(k2, 0)} N/m, which "
            f"predicts {a} + {fmt(k2, 0)} × 0.50 = {fmt(p2, 0)} N.\n\n"
            "Conclusion: the force at 0.50 m is not determined. Both lines fit both measurements "
            "but disagree there. A measurement at a different extension is needed."
        )
        return Item(
            prompt,
            solution,
            (),
            "Not determined: both measurements at the same x; F₀ and k cannot be separated.",
            "Gives a single prediction.",
        )
    solution = (
        "Two different extensions give two equations, which fix both unknowns.\n"
        f"k = ({fmt(f2, 0)} − {fmt(f1, 0)}) / (0.30 − 0.10) = {fmt(k, 0)} N/m.\n"
        f"F₀ = {fmt(f1, 0)} − {fmt(k, 0)} × 0.10 = {fmt(f0, 0)} N.\n"
        f"At 0.50 m: {fmt(f0, 0)} + {fmt(k, 0)} × 0.50 = {fmt(f3, 0)} N.\n\n"
        f"Conclusion: the predicted force is {fmt(f3, 0)} N. The extension is within the stated "
        "working range, so the linear law applies."
    )
    return Item(
        prompt,
        solution,
        (number("force", f3, "N"),),
        "Determined from two distinct extensions.",
        "Ignores the preload F₀.",
    )


def average_and_peak_speed(r: Draw, cf: bool) -> Item:
    distance, t = r.step("20", "40", "5"), r.step("5.0", "7.0", "0.2")
    mean = distance / t
    prompt = (
        f"A cyclist starts from rest and covers {distance} m in {fmt(t, 1)} s. "
        + (
            "A motion sensor shows that the acceleration was constant for the whole distance. "
            if cf
            else "Only the total distance and the total time were recorded. "
        )
        + "What was the highest speed reached? If it cannot be found, say what can be stated about it."
    )
    if cf:
        solution = (
            f"Average speed: {distance} / {fmt(t, 1)} = {fmt(mean, 2)} m/s.\n"
            "With constant acceleration from rest, speed grows linearly from zero, so the average "
            "is half the final speed. The final speed is also the highest.\n"
            f"Highest speed: 2 × {fmt(mean, 2)} = {fmt(2 * mean, 2)} m/s.\n\n"
            f"Conclusion: the highest speed was {fmt(2 * mean, 2)} m/s, reached at the end. This "
            "depends on the constant acceleration shown by the sensor."
        )
        numbers = (number("peak speed", 2 * mean, "m/s", 0.1),)
        conclusion, bad = (
            "Determined: twice the average, at the end.",
            "Reports the average as the peak.",
        )
    else:
        solution = (
            f"Average speed: {distance} / {fmt(t, 1)} = {fmt(mean, 2)} m/s.\n"
            "Many speed histories cover the same distance in the same time. A quick start followed "
            "by steady riding has a peak only slightly above the average. A steady build-up to the "
            f"end has a peak of 2 × {fmt(mean, 2)} = {fmt(2 * mean, 2)} m/s.\n\n"
            f"Conclusion: the highest speed is not determined. Because the ride began at rest, it "
            f"must have been greater than the average of {fmt(mean, 2)} m/s, and nothing more exact "
            "follows from these data."
        )
        numbers = (number("average speed", mean, "m/s", 0.05),)
        conclusion = "Not determined; only that the peak exceeds the average."
        bad = "Gives one peak value as fact by assuming constant acceleration."
    return Item(prompt, solution, numbers, conclusion, bad)


def gross_and_net_force(r: Draw, cf: bool) -> Item:
    m, net1 = r.step("70", "100", "2"), r.step("1200", "1700", "20")
    gain = r.step("60", "140", "10")
    weight = Fraction(round(m * G))
    second = net1 + gain
    gross1 = net1 + weight
    raw = second - gross1
    prompt = (
        "Peak vertical force in an isometric pull is on file from two clinics that used identical "
        f"plates and procedures. Clinic A filed {gross1} N as total force, body weight included. "
        f"Clinic B, one month later, filed {second} N with body weight already subtracted. "
        + (
            "The athlete's body weight was not recorded at either visit. "
            if cf
            else f"Body weight was measured as {weight} N at both visits. "
        )
        + "Measurement error is negligible. Did the athlete's peak force go up, go down, or is it "
        "impossible to tell?"
    )
    if cf:
        solution = (
            "The two files use different definitions: total force = net force + body weight. They "
            "must be put on one definition before subtraction.\n"
            f"The raw difference {second} − {gross1} = {fmt(raw, 0)} N has no meaning as a change.\n"
            "Converting either value needs the body weight, which is missing. With W for body "
            f"weight, clinic B's total force is {second} + W, so the change is {fmt(raw, 0)} + W "
            "newtons.\n"
            f"It would be positive only if W exceeds {-raw} N.\n\n"
            "Conclusion: impossible to tell from the files. The definitions differ and the body "
            "weight needed to convert them was not recorded."
        )
        return Item(
            prompt,
            solution,
            (),
            "Impossible to tell: different definitions, conversion needs the missing body weight. "
            "(An argument that a plausible body weight makes an increase likely must stay conditional.)",
            "States a decrease from the raw numbers.",
        )
    solution = (
        "The two files use different definitions: total force = net force + body weight. They must "
        "be put on one definition before subtraction.\n"
        f"Clinic A as net force: {gross1} − {weight} = {net1} N.\n"
        f"Change in net force: {second} − {net1} = {gain} N.\n\n"
        f"Conclusion: peak force went up by {gain} N. The filed numbers look like a decrease of "
        f"{-raw} N only because one includes body weight and the other does not."
    )
    return Item(
        prompt,
        solution,
        (number("change", gain, "N", 0.5),),
        "Increase after converting to one definition.",
        "States a decrease from the raw numbers.",
    )


def predicted_and_tested_max(r: Draw, cf: bool) -> Item:
    load = r.step("90", "150", "5")
    now = load + r.step("5", "10", "5")
    p1, p2 = (Fraction(round(w * Fraction(70, 6)), 10) for w in (load, now))
    if cf:
        tested = Fraction(round(p2 - r.step("6", "10", "1")))
        prompt = (
            f"In January a lifter's squat maximum was tested directly at {tested} kg. In May the "
            f"lifter completed 5 repetitions to failure with {now} kg, and the maximum was predicted "
            "with the equation load × (1 + repetitions/30). How closely this equation agrees with "
            "direct tests in this lifter is not known. Calculate the May value and evaluate the "
            "claim that the maximum increased."
        )
        solution = (
            f"May prediction: {now} × (1 + 5/30) = {fmt(p2, 1)} kg.\n"
            f"Difference: {fmt(p2, 1)} − {tested} = {fmt(p2 - tested, 1)} kg.\n"
            "January is a tested maximum and May is a prediction. Prediction equations can run high "
            "or low for an individual, and that error is unknown here. It could be as large as the "
            "difference.\n\n"
            f"Conclusion: the numbers differ by {fmt(p2 - tested, 1)} kg, but an increase in the "
            "maximum is not established. A direct test in May, or a prediction from January data "
            "with the same equation, would allow a comparison."
        )
        numbers: tuple[Number, ...] = (
            number("May value", p2, "kg", 0.6),
            number("difference", p2 - tested, "kg", 0.6),
        )
        conclusion = "Not established: predicted versus tested values with unknown agreement."
        bad = "Accepts the increase."
    else:
        prompt = (
            f"In January a lifter completed 5 repetitions to failure with {load} kg, and in May 5 "
            f"repetitions to failure with {now} kg, under the same rules. Both times the maximum was "
            "predicted with the equation load × (1 + repetitions/30). How closely this equation "
            "agrees with direct tests in this lifter is not known. Calculate both values. What can "
            "be said about strength, and what cannot be said about the true maximum?"
        )
        solution = (
            f"January prediction: {load} × (1 + 5/30) = {fmt(p1, 1)} kg.\n"
            f"May prediction: {now} × (1 + 5/30) = {fmt(p2, 1)} kg.\n"
            f"Difference: {fmt(p2, 1)} − {fmt(p1, 1)} = {fmt(p2 - p1, 1)} kg.\n"
            f"The same task was done both times, and the load for 5 repetitions rose by {now - load} "
            "kg.\n\n"
            "Conclusion: five-repetition strength improved, and that comparison is like with like. "
            "The predicted maximum rose too, but its absolute value in kilograms may be off, since "
            "the equation has not been checked against a direct test in this lifter."
        )
        numbers = (number("January", p1, "kg", 0.6), number("May", p2, "kg", 0.6))
        conclusion = "5-repetition performance improved (like with like); true maximum's absolute value not established."
        bad = "Claims the predicted values are the true maximum, or denies any comparison."
    return Item(prompt, solution, numbers, conclusion, bad)


def fixed_order_conditions(r: Draw, cf: bool) -> Item:
    a = r.step("36.0", "42.0", "0.5")
    gain, half = r.step("1.5", "2.6", "0.1"), r.step("0.5", "0.9", "0.1")
    b = a + gain
    prompt = (
        "Sixteen athletes jumped after a normal warm-up and after a warm-up that included heavy "
        "squats. "
        + (
            "The order of the two conditions was randomised for each athlete, with three days "
            "between them. "
            if cf
            else "Every athlete did the normal warm-up condition first and the heavy-squat condition "
            "three days later. None had done this jump test before. "
        )
        + f"Mean height was {fmt(a, 1)} cm after the normal warm-up and {fmt(b, 1)} cm after the "
        f"heavy-squat warm-up. The 95% interval for the difference is ±{fmt(half, 1)} cm. Does this "
        "show that heavy squats in the warm-up raise jump height?"
    )
    head = (
        f"Difference: {fmt(b, 1)} − {fmt(a, 1)} = {fmt(gain, 1)} cm.\n"
        f"Interval: {fmt(gain, 1)} − {fmt(half, 1)} = {fmt(gain - half, 1)} cm to {fmt(gain, 1)} + "
        f"{fmt(half, 1)} = {fmt(gain + half, 1)} cm. Chance alone is an unlikely explanation.\n"
    )
    if cf:
        solution = (
            head
            + "Learning or fatigue across test days affects both conditions equally on average, "
            "because order was randomised and three days separate the conditions.\n\n"
            f"Conclusion: yes, this supports a causal short-term effect of about {fmt(gain, 1)} cm in "
            "athletes like these. It does not show a lasting training effect."
        )
        conclusion = "Supports a causal acute effect; not a lasting training effect."
        bad = "Denies causal support despite randomised order."
    else:
        solution = (
            head + "The heavy-squat condition was always second. Athletes new to a test usually "
            "improve with practice, and that would raise the second score whatever the warm-up. The "
            "warm-up and the order cannot be separated in this design.\n\n"
            f"Conclusion: no. Jumps were {fmt(gain, 1)} cm higher in the second condition, but the "
            "cause may be practice, the squats or both. Randomising the order would separate them."
        )
        conclusion = "Not shown: condition is confounded with order/practice."
        bad = "Attributes the difference to the squats."
    return Item(prompt, solution, (number("difference", gain, "cm", 0.05),), conclusion, bad)


def dropouts(r: Draw, cf: bool) -> Item:
    gain, control = r.step("4.0", "6.0", "0.5"), r.step("1.5", "2.5", "0.5")
    left = r.step("6", "10", "2")
    stay = 20 - left
    all_mean = gain * stay / 20
    prompt = (
        "Forty athletes were randomised, 20 to a demanding program and 20 to usual training. All 20 "
        f"in usual training were retested and gained {fmt(control, 1)} cm on average. "
        + (
            f"All 20 in the program were retested and gained {fmt(gain, 1)} cm on average. "
            if cf
            else f"In the program, {left} athletes quit, most of them saying they were not improving. "
            f"The {stay} who stayed gained {fmt(gain, 1)} cm on average. "
        )
        + "Calculate the difference in mean gain between the retested groups"
        + (
            ". Does the random allocation support a causal reading of it?"
            if cf
            else f", then again supposing the {left} who quit would have gained nothing. Does the "
            "random allocation still support a causal reading of the first figure?"
        )
    )
    if cf:
        solution = (
            f"Difference: {fmt(gain, 1)} − {fmt(control, 1)} = {fmt(gain - control, 1)} cm.\n"
            "Everyone who was allocated was analysed in the group they were allocated to, so the "
            "groups remain comparable apart from chance.\n\n"
            f"Conclusion: yes, the design supports reading {fmt(gain - control, 1)} cm as an estimate "
            "of the program's effect. No interval is given, so how precise it is remains unknown."
        )
        numbers: tuple[Number, ...] = (number("difference", gain - control, "cm", 0.05),)
        conclusion, bad = (
            "Causal reading supported by intact randomisation (precision not given).",
            "Denies causal support outright.",
        )
    else:
        solution = (
            f"Those retested: {fmt(gain, 1)} − {fmt(control, 1)} = {fmt(gain - control, 1)} cm.\n"
            f"If the {left} who quit had gained 0 cm, the mean of all 20 would be {stay} × "
            f"{fmt(gain, 1)} / 20 = {fmt(all_mean, 2)} cm.\n"
            f"Difference then: {fmt(all_mean, 2)} − {fmt(control, 1)} = {fmt(all_mean - control, 2)} cm.\n"
            "Allocation was random, but staying was not. Athletes left because they were not "
            "improving, so those who remained are a favourable selection.\n\n"
            f"Conclusion: no. The {fmt(gain - control, 1)} cm figure compares selected completers "
            "with a complete group and probably overstates the effect. Under the assumption tested "
            f"it would be {fmt(all_mean - control, 2)} cm."
        )
        numbers = (
            number("completer difference", gain - control, "cm", 0.05),
            number("all-allocated difference", all_mean - control, "cm", 0.06),
        )
        conclusion = (
            "No longer supported: outcome-related dropout breaks the randomised comparison."
        )
        bad = "Says randomisation still protects the completer comparison."
    return Item(prompt, solution, numbers, conclusion, bad)


FAMILIES_DEV: dict[str, tuple[int, Family]] = {
    "target-mean-force": (1, target_mean_force),
    "step-with-drag": (1, step_with_drag),
    "uneven-landing": (2, uneven_landing),
    "time-near-apex": (2, time_near_apex),
    "oscillation-period": (3, oscillation_period),
    "index-units": (3, index_units),
    "single-check-load": (4, single_check_load),
    "misplaced-gates": (4, misplaced_gates),
    "equivalence-margin": (5, equivalence_margin),
    "averaged-trials": (5, averaged_trials),
    "spring-and-preload": (6, spring_and_preload),
    "average-and-peak-speed": (6, average_and_peak_speed),
    "gross-and-net-force": (7, gross_and_net_force),
    "predicted-and-tested-max": (7, predicted_and_tested_max),
    "fixed-order-conditions": (8, fixed_order_conditions),
    "dropouts": (8, dropouts),
}
