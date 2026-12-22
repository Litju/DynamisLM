# ruff: noqa: E501, RUF001 - scientific text uses the typographic minus and multiplication signs
"""Original worked-solution families, two per Reason domain, used from the first diagnostic on."""

from __future__ import annotations

from fractions import Fraction

from projects.reason.conversation.core import Draw, Family, G, Item, Number, fmt, number, signed

Half = Fraction(1, 2)


def total_or_net_force(r: Draw, cf: bool) -> Item:
    who, m = r.who(), r.step("58", "96", "1")
    v0, t = r.step("-0.60", "0.30", "0.05"), r.step("0.20", "0.36", "0.02")
    excess = r.step("300", "700", "10")
    weight = m * G
    force = excess if cf else Fraction(round(weight + excess))
    net = force if cf else force - weight
    impulse = net * t
    v = v0 + impulse / m
    described = (
        "mean net vertical force, with body weight already subtracted, is"
        if cf
        else "mean total vertical ground reaction force, with body weight still included, is"
    )
    prompt = (
        f"A {who} of mass {m} kg pushes against a force plate for {fmt(t, 2)} s. At the start of "
        f"this window the centre of mass moves vertically at {signed(v0, 2)} m/s (up is positive). "
        f"Over the window the {described} {fmt(force, 0)} N. Take g = 9.81 m/s². Find the net "
        "vertical impulse and how fast, and in which direction, the centre of mass is then moving."
    )
    first = (
        f"The reported {fmt(force, 0)} N is already net of body weight, so subtracting weight "
        "again would count it twice.\n"
        if cf
        else f"The plate force still includes the support of body weight, which must be removed.\n"
        f"Body weight: m·g = {m} kg × 9.81 m/s² = {fmt(weight, 1)} N.\n"
        f"Mean net force: {fmt(force, 0)} N − {fmt(weight, 1)} N = {fmt(net, 1)} N.\n"
    )
    solution = (
        "Only the net external force changes momentum: J_net = F_net·Δt = m·(v_end − v_start).\n"
        + first
        + f"Net impulse: J = {fmt(net, 0 if cf else 1)} N × {fmt(t, 2)} s = {fmt(impulse, 1)} N·s.\n"
        f"Velocity change: Δv = {fmt(impulse, 1)} N·s / {m} kg = {fmt(impulse / m, 2)} m/s.\n"
        f"End velocity: v_end = {fmt(v0, 2)} + {fmt(impulse / m, 2)} = {fmt(v, 2)} m/s.\n\n"
        f"Conclusion: the net impulse is {signed(impulse, 1)} N·s and the centre of mass leaves "
        f"the window at {signed(v, 2)} m/s. The window is not stated to end at take-off, so this "
        "is not a jump height or take-off result."
    )
    return Item(
        prompt,
        solution,
        (number("net impulse", impulse, "N·s"), number("end velocity", v, "m/s", 0.02)),
        "Uses the force as net without subtracting weight again."
        if cf
        else "Subtracts body weight before forming the impulse and includes the initial velocity.",
        "Wrong treatment of body weight, ignored or sign-flipped initial velocity.",
    )


def landing_reversal(r: Draw, cf: bool) -> Item:
    who, m = r.who(), r.step("56", "98", "1")
    speed = r.step("2.2", "3.4", "0.1")
    needed = m * speed
    impulse = Fraction(round(needed * r.step("0.55", "0.85", "0.05")))
    if cf:
        impulse = Fraction(round(needed)) + r.step("30", "80", "5")
    v = -speed + impulse / m
    prompt = (
        f"A {who} ({m} kg) touches down with a downward vertical velocity of {fmt(speed, 1)} m/s. "
        "During the first part of ground contact the body-weight-corrected net vertical impulse is "
        f"+{impulse} N·s, with up positive. What is the vertical velocity at the end of that "
        "interval, and is the centre of mass still descending, momentarily at rest, or rising? "
        "What net impulse would have been exactly enough to stop the descent?"
    )
    state = "rising" if cf else "still descending"
    solution = (
        "Use impulse–momentum with signs: v_end = v_start + J_net/m. Up is positive, so the "
        f"touchdown velocity is −{fmt(speed, 1)} m/s.\n"
        f"Velocity change: J/m = {impulse} N·s / {m} kg = {fmt(impulse / m, 2)} m/s.\n"
        f"End velocity: v_end = −{fmt(speed, 1)} + {fmt(impulse / m, 2)} = {fmt(v, 2)} m/s.\n"
        "Stopping impulse: the velocity must change by the full touchdown speed, so "
        f"J_stop = {m} kg × {fmt(speed, 1)} m/s = {fmt(needed, 1)} N·s.\n\n"
        f"Conclusion: the end velocity is {signed(v, 2)} m/s, so the centre of mass is {state}. "
        f"The delivered {impulse} N·s is {'more' if cf else 'less'} than the {fmt(needed, 1)} N·s "
        "needed to stop the descent, which agrees with that sign."
    )
    return Item(
        prompt,
        solution,
        (number("end velocity", v, "m/s", 0.02), number("stopping impulse", needed, "N·s")),
        f"The centre of mass is {state}.",
        "Treats the touchdown velocity as positive or states the wrong direction.",
    )


def flight_time_posture(r: Draw, cf: bool) -> Item:
    who, t = r.who(), r.step("0.440", "0.640", "0.004")
    h, v = G * t * t / 8, G * t / 2
    posture = (
        "Video shows that the athlete left the mat with legs extended but touched down with hips "
        "and knees clearly bent, so the centre of mass was lower at landing than at take-off by an "
        "unmeasured amount."
        if cf
        else "Video confirms the same body posture at take-off and touchdown, so the centre of "
        "mass is at the same height at both instants."
    )
    prompt = (
        f"A contact mat records a flight time of {fmt(t, 3)} s for a {who}'s vertical jump. "
        f"{posture} Neglect air resistance and use g = 9.81 m/s². Does the flight time determine how "
        "far the centre of mass rose after leaving the mat? If it does, calculate "
        "it. If not, give the value the usual formula would return and explain how it is wrong."
    )
    common = (
        "The formula h = g·T²/8 assumes that ascent and descent each take half the flight time. "
        "That needs equal centre-of-mass heights at take-off and landing.\n"
    )
    calc = (
        f"T² = {fmt(t, 3)}² = {fmt(t * t, 4)}, and h = 9.81 × {fmt(t * t, 4)} / 8 = "
        f"{fmt(h, 3)} m.\n"
    )
    if cf:
        solution = (
            common
            + "Here the landing height is lower. The body falls further than it rose, so the "
            "descent takes longer than the ascent and half the flight time is too long for the "
            "ascent.\nThe usual formula would return: "
            + calc
            + f"\nConclusion: no, the rise is not determined. {fmt(h, 3)} m overestimates it, "
            "and the size of the error cannot be corrected without the difference in "
            "centre-of-mass height between take-off and landing."
        )
    else:
        solution = (
            common
            + "The matched posture supplies that condition, so ascent lasts T/2 and the take-off "
            f"velocity is v = g·T/2 = 9.81 × {fmt(t, 3)} / 2 = {fmt(v, 2)} m/s.\n"
            + calc
            + f"\nConclusion: yes. The centre of mass rose {fmt(h, 3)} m above its take-off "
            "height, given matched posture and negligible air resistance. This is not the rise "
            "above standing height."
        )
    return Item(
        prompt,
        solution,
        (number("formula rise", h, "m", 0.003),),
        "Not determined; the formula overestimates because landing is lower."
        if cf
        else "Determined, because take-off and landing heights match.",
        "Accepts the value as the true rise, or says the formula underestimates."
        if cf
        else "Declines to determine the rise.",
    )


def release_height(r: Draw, cf: bool) -> Item:
    y0, v = r.step("1.60", "2.30", "0.05"), r.step("5.0", "9.0", "0.2")
    rise = v * v / (2 * G)
    top = y0 + rise
    air = (
        "The ball is a light foam ball, and air drag on it is not negligible; its drag properties "
        "were not measured."
        if cf
        else "The ball is dense and air drag is negligible."
    )
    prompt = (
        f"A medicine-ball drill uses a vertical throw. The ball leaves the hands {fmt(y0, 2)} m "
        f"above the floor, moving straight up at {fmt(v, 1)} m/s. {air} With g = 9.81 m/s², what "
        "can be concluded about the greatest height above the floor? Give a number and say what "
        "kind of number it is (the predicted height, or only a limit)."
    )
    body = (
        "Without drag, mechanical energy is conserved after release, so the rise above the release "
        "point is v²/(2g).\n"
        f"Rise: {fmt(v, 1)}² / (2 × 9.81) = {fmt(v * v, 2)} / 19.62 = {fmt(rise, 2)} m.\n"
        f"Add the release height: {fmt(y0, 2)} + {fmt(rise, 2)} = {fmt(top, 2)} m above the floor.\n"
    )
    if cf:
        solution = (
            body + "Drag on the way up acts downward together with gravity and removes energy, so "
            "the real ball stops sooner than this.\n\n"
            f"Conclusion: {fmt(top, 2)} m is only an upper limit. The actual peak is lower, and "
            "by how much cannot be calculated without the drag properties of the ball."
        )
    else:
        solution = (
            body + "Gravity is the only force that matters after release, so the model applies.\n\n"
            f"Conclusion: the predicted greatest height is {fmt(top, 2)} m above the floor, of "
            f"which {fmt(rise, 2)} m is gained after release."
        )
    return Item(
        prompt,
        solution,
        (number("height above floor", top, "m", 0.03),),
        "Only an upper limit; actual peak is lower by an unknown amount."
        if cf
        else "This is the predicted greatest height.",
        "Omits release height, or gives the drag-free value as the actual peak when drag matters.",
    )


def rise_formula_dimension(r: Draw, cf: bool) -> Item:
    who, m = r.who(), r.step("55", "95", "1")
    impulse = r.step("140", "240", "2")
    v = impulse / m
    h = v * v / (2 * G)
    formula = "h = J²/(2·m·g)" if cf else "h = J²/(2·m²·g)"
    prompt = (
        f"A spreadsheet estimates how far a {who}'s centre of mass rises after take-off from the "
        f"net vertical impulse J = {impulse} N·s accumulated from rest to take-off, body mass "
        f"m = {m} kg and g = 9.81 m/s². It uses {formula}. Check the dimensions of this formula "
        "first. If they are those of a length, evaluate it. If they are not, say so, identify the "
        "error and give the correct rise."
    )
    dims = (
        "Units: 1 N·s = 1 kg·m/s, so J² has units kg²·m²/s². "
        + (
            "The denominator m·g has units kg·m/s². The quotient has units kg·m, which is not a "
            "length.\n"
            if cf
            else "The denominator m²·g has units kg²·m/s². The quotient has units m, a length.\n"
        )
        + "The physics gives the same test: from rest v = J/m, and the rise is v²/(2g), which is "
        "J²/(2·m²·g) with mass squared.\n"
    )
    calc = (
        f"Take-off velocity: v = {impulse} / {m} = {fmt(v, 3)} m/s.\n"
        f"Rise: h = {fmt(v, 3)}² / (2 × 9.81) = {fmt(h, 3)} m.\n\n"
    )
    end = (
        f"Conclusion: the spreadsheet formula is dimensionally wrong because mass must be squared. "
        f"Its output cannot be read as metres. The correct rise is {fmt(h, 3)} m."
        if cf
        else f"Conclusion: the formula is dimensionally consistent and also follows from "
        f"impulse–momentum and ballistic flight. The rise is {fmt(h, 3)} m."
    )
    return Item(
        prompt,
        dims + calc + end,
        (number("rise", h, "m", 0.006),),
        "Rejects the stated formula: units kg·m, mass must be squared."
        if cf
        else "Accepts the stated formula as a length.",
        "Wrong dimensional verdict, even with a correct rise.",
    )


def power_formula_dimension(r: Draw, cf: bool) -> Item:
    f, v = r.step("900", "1900", "20"), r.step("0.8", "2.0", "0.1")
    p = f * v
    formula = "P = F·v²" if cf else "P = F·v"
    prompt = (
        f"During a barbell pull the instantaneous upward force on the bar is F = {f} N and the bar "
        f"moves up at v = {fmt(v, 1)} m/s. An analysis script reports instantaneous power as "
        f"{formula}, labelled in watts. Does the expression have the dimensions of power? State "
        "the power delivered to the bar at this instant."
    )
    if cf:
        solution = (
            "Power is work per unit time, so 1 W = 1 J/s = 1 N·m/s.\n"
            "F·v² has units N·m²/s², which is N·m/s multiplied by an extra m/s. It is not a power, "
            "so the label 'watts' is wrong whatever number the script prints.\n"
            "Work rate for a force along the motion is P = F·v.\n"
            f"P = {f} N × {fmt(v, 1)} m/s = {fmt(p, 0)} W.\n\n"
            "Conclusion: the script's expression is dimensionally invalid because velocity is "
            f"squared. The instantaneous power delivered to the bar is {fmt(p, 0)} W."
        )
    else:
        solution = (
            "Power is work per unit time, so 1 W = 1 J/s = 1 N·m/s.\n"
            "F·v has units N·m/s, which is exactly the watt. It is also the correct work rate for "
            "a force along the direction of motion.\n"
            f"P = {f} N × {fmt(v, 1)} m/s = {fmt(p, 0)} W.\n\n"
            "Conclusion: the expression is dimensionally valid, and the instantaneous power "
            f"delivered to the bar is {fmt(p, 0)} W. This is not the mean power of the lift."
        )
    return Item(
        prompt,
        solution,
        (number("power", p, "W"),),
        "Rejects F·v² as not a power." if cf else "Accepts F·v as a power.",
        "Wrong dimensional verdict, or reports F·v² as the power.",
    )


def shared_offset(r: Draw, cf: bool) -> Item:
    who, b = r.who(), r.step("0.006", "0.014", "0.001")
    first = r.step("0.180", "0.260", "0.002")
    change = -(b + r.step("0.002", "0.005", "0.001"))
    second = first + change
    device = (
        "The mat was replaced between sessions by another unit. Each unit adds its own constant "
        "offset to every reading, and the two offsets may differ"
        if cf
        else "Both sessions used the same mat, which adds one constant offset to every reading. "
        "The offset did not change between sessions"
    )
    prompt = (
        f"A {who}'s ground contact time is read as {fmt(first, 3)} s in session 1 and "
        f"{fmt(second, 3)} s in session 2. {device}; any offset is known only to lie within "
        f"±{fmt(b, 3)} s. There is no other measurement error. What range of true changes "
        "(session 2 minus session 1) is compatible with the readings, and is a true reduction "
        "established?"
    )
    head = (
        "Write each reading as true value plus offset. The change in readings is then the true "
        "change plus (offset 2 − offset 1).\n"
        f"Change in readings: {fmt(second, 3)} − {fmt(first, 3)} = {fmt(change, 3)} s.\n"
    )
    if cf:
        lo, hi = change - 2 * b, change + 2 * b
        solution = (
            head + "Two separate offsets do not cancel. Each can sit at opposite ends of its "
            f"range, so their difference can reach 2 × {fmt(b, 3)} = {fmt(2 * b, 3)} s.\n"
            f"Lower limit: {fmt(change, 3)} − {fmt(2 * b, 3)} = {fmt(lo, 3)} s.\n"
            f"Upper limit: {fmt(change, 3)} + {fmt(2 * b, 3)} = {fmt(hi, 3)} s.\n\n"
            f"Conclusion: the true change lies between {fmt(lo, 3)} s and {signed(hi, 3)} s. This "
            "includes zero, so a reduction is not established. It is not shown to be absent either."
        )
        numbers: tuple[Number, ...] = (
            number("lower", lo, "s", 5e-4),
            number("upper", hi, "s", 5e-4),
        )
    else:
        solution = (
            head + "The same unchanged offset is in both readings, so offset 2 − offset 1 = 0 and "
            f"it cancels. The ±{fmt(b, 3)} s limit affects each absolute contact time but not "
            "their difference.\n\n"
            f"Conclusion: the true change is exactly {fmt(change, 3)} s under the stated error "
            "model, so a true reduction in contact time is established. Nothing here says why it "
            "happened or whether it matters in practice."
        )
        numbers = (number("change", change, "s", 5e-4),)
    return Item(
        prompt,
        solution,
        numbers,
        "Reduction not established; interval uses twice the single-unit bound and contains zero."
        if cf
        else "Offset cancels: single value, reduction established.",
        "Uses one bound instead of two, or cancels separate offsets."
        if cf
        else "Applies the offset bound to the difference although the offset is shared.",
    )


def two_point_calibration(r: Draw, cf: bool) -> Item:
    slope, zero = r.step("480", "560", "4"), r.step("0.10", "0.40", "0.05")
    low, high = Fraction(200), Fraction(1200)
    v1, v2 = zero + low / slope, zero + high / slope
    v1, v2 = Fraction(round(v1 * 1000), 1000), Fraction(round(v2 * 1000), 1000)
    gain = (high - low) / (v2 - v1)
    target = r.step("620", "980", "20") if not cf else r.step("2600", "3200", "50")
    reading = Fraction(round((v1 + (target - low) / gain) * 1000), 1000)
    force = low + gain * (reading - v1)
    prompt = (
        "A strain-gauge handle is calibrated by hanging known loads. A 200 N load gives "
        f"{fmt(v1, 3)} V and a 1200 N load gives {fmt(v2, 3)} V. The manufacturer states that the "
        "response is linear with a constant zero offset between 0 and 1500 N and gives no "
        f"information above that. An athlete's pull gives {fmt(reading, 3)} V. What force does the "
        "calibration line give for this reading, and is that value supported as a calibrated "
        "measurement?"
    )
    solution = (
        "Two known loads fix both the slope and the zero offset of a straight line.\n"
        f"Voltage span: {fmt(v2, 3)} − {fmt(v1, 3)} = {fmt(v2 - v1, 3)} V for a force span of "
        "1000 N.\n"
        f"Slope: 1000 / {fmt(v2 - v1, 3)} = {fmt(gain, 1)} N/V.\n"
        f"Voltage above the 200 N point: {fmt(reading, 3)} − {fmt(v1, 3)} = "
        f"{fmt(reading - v1, 3)} V.\n"
        f"Force: 200 + {fmt(gain, 1)} × {fmt(reading - v1, 3)} = {fmt(force, 0)} N.\n\n"
        + (
            f"Conclusion: the line returns about {fmt(force, 0)} N, but this is an extrapolation "
            "beyond 1500 N, where linearity is not documented. It is not a supported calibrated "
            "measurement. Known loads near that force would be needed."
            if cf
            else f"Conclusion: the pull is {fmt(force, 0)} N. It lies inside the 0–1500 N linear "
            "range and between the two calibration loads, so the calibration supports it."
        )
    )
    return Item(
        prompt,
        solution,
        (number("force", force, "N", max(5.0, float(force) * 0.01)),),
        "Extrapolation beyond the documented range; not a supported measurement."
        if cf
        else "Inside the documented linear range; supported.",
        "Ignores the zero offset, or gives the wrong support verdict.",
    )


def session_bounds(r: Draw, cf: bool) -> Item:
    who, b = r.who(), r.step("14", "26", "1")
    first = r.step("1500", "2600", "10")
    change = 2 * b + r.step("8", "24", "2")
    if cf:
        change = 2 * b - r.step("4", "12", "1")
    second = first + change
    lo, hi = change - 2 * b, change + 2 * b
    prompt = (
        f"A {who}'s peak isometric force is {first} N in the first session and {second} N in the "
        f"second, using one method throughout. In each session the reading can differ from the true "
        f"value by at most {b} N, in either direction and independently of the other session. Give "
        "the range of possible true changes and decide whether an increase is established."
    )
    solution = (
        f"Observed change: {second} − {first} = {change} N.\n"
        "Each session has its own error. In the worst case one reading is high and the other low, "
        "so the two bounds add when readings are subtracted.\n"
        f"Bound on the change: {b} + {b} = {2 * b} N.\n"
        f"Lowest true change: {change} − {2 * b} = {fmt(lo, 0)} N.\n"
        f"Highest true change: {change} + {2 * b} = {hi} N.\n\n"
        + (
            f"Conclusion: the true change is between {fmt(lo, 0)} N and +{hi} N. Zero and small "
            "decreases remain possible, so an increase is not established. That is not evidence "
            "that nothing changed."
            if cf
            else f"Conclusion: the true change is between +{lo} N and +{hi} N. Every value is "
            "positive, so an increase is established under these bounds. Its cause and practical "
            "value are separate questions."
        )
    )
    return Item(
        prompt,
        solution,
        (number("lower", lo, "N", 0.5), number("upper", hi, "N", 0.5)),
        "Increase not established (not the same as no change)." if cf else "Increase established.",
        "Uses a single session's bound for the difference, or claims no change occurred.",
    )


def minimal_detectable_change(r: Draw, cf: bool) -> Item:
    te = r.step("0.8", "1.8", "0.1")
    root2 = Fraction(2**0.5).limit_denominator(10**9)
    mdc = Fraction("1.96") * root2 * te
    margin = r.step("0.5", "1.2", "0.1")
    change = Fraction(round((mdc - margin if cf else mdc + margin) * 10), 10)
    prompt = (
        "In a reliability study matching this protocol, the typical error (within-athlete standard "
        f"deviation of a single test) of jump height is {fmt(te, 1)} cm. One {r.who()} is tested "
        f"once before and once after a season, and the score rises by {fmt(change, 1)} cm. Assume "
        "independent, normally distributed test errors. Calculate the 95% minimal detectable "
        "change for this single-athlete comparison and interpret the observed rise."
    )
    sd = root2 * te
    solution = (
        "A change is the difference of two noisy scores. Independent errors add in variance, so "
        "the standard deviation of a difference is √2 times the typical error.\n"
        f"SD of the difference: √(2) × {fmt(te, 1)} = {fmt(sd, 2)} cm.\n"
        f"95% minimal detectable change: 1.96 × {fmt(sd, 2)} = {fmt(mdc, 2)} cm.\n"
        f"The observed rise is {fmt(change, 1)} cm, which is {'below' if cf else 'above'} "
        f"{fmt(mdc, 2)} cm.\n\n"
        + (
            "Conclusion: test noise alone could plausibly produce this rise, so a real change is "
            "not detected at the 95% level. The athlete may still have changed by an amount this "
            "test cannot resolve."
            if cf
            else "Conclusion: the rise exceeds what test noise would usually produce, so a real "
            "change is detected at the 95% level. This does not show that the change is "
            "practically important or what caused it."
        )
    )
    return Item(
        prompt,
        solution,
        (number("MDC95", mdc, "cm", 0.06),),
        "Not detected; does not show no change." if cf else "Detected beyond noise at 95%.",
        "Omits √2, or reads non-detection as proof of no change.",
    )


def mass_from_impulse(r: Draw, cf: bool) -> Item:
    m, v = r.step("60", "110", "1"), r.step("1.2", "2.8", "0.2")
    a, c = r.step("55", "70", "5"), r.step("80", "100", "5")
    j = Fraction(0) if cf else m * v
    v = Fraction(0) if cf else v
    prompt = (
        "A processing file lost the athlete's mass. For one window starting from rest it still "
        f"holds the net vertical impulse, {fmt(j, 1)} N·s, and the final vertical velocity, "
        f"{fmt(v, 1)} m/s. Both are exact. Can the mass be recovered from these two values? If so, "
        f"calculate it. If not, test {a} kg and {c} kg to show why."
    )
    if cf:
        solution = (
            "From rest, impulse–momentum gives J = m·v.\n"
            "Solving for mass means dividing by v, which is not allowed when v = 0. The equation "
            "becomes 0 = m × 0, which is true for every mass.\n"
            f"Check {a} kg: {a} × 0 = 0 N·s, which matches the file.\n"
            f"Check {c} kg: {c} × 0 = 0 N·s, which also matches.\n\n"
            "Conclusion: no. Different masses fit the data equally well, so the mass is not "
            "identifiable from this window. A window with a nonzero velocity change, or a "
            "quiet-standing weight, would identify it."
        )
        return Item(
            prompt,
            solution,
            (),
            "Not identifiable: 0 = m·0 holds for every mass; both candidates fit.",
            "Gives any single mass, or says the mass is zero.",
        )
    solution = (
        "From rest, impulse–momentum gives J = m·v, and v is not zero, so m = J/v is unique.\n"
        f"m = {fmt(j, 1)} / {fmt(v, 1)} = {fmt(m, 0)} kg.\n"
        f"Check: {fmt(m, 0)} × {fmt(v, 1)} = {fmt(j, 1)} N·s, as recorded.\n\n"
        f"Conclusion: yes. The mass is {fmt(m, 0)} kg, and no other mass satisfies both values."
    )
    return Item(
        prompt,
        solution,
        (number("mass", m, "kg", 0.5),),
        "Identified uniquely.",
        "Declines, or picks a candidate mass.",
    )


def supported_system_mass(r: Draw, cf: bool) -> Item:
    m, a = r.step("80", "140", "2"), r.step("1.5", "4.5", "0.5")
    force = m * (G + a)
    other = a + Fraction(2)
    prompt = (
        "An athlete holding a loaded bar drives upward while standing on a force plate. At one "
        "instant the "
        f"plate reads a total vertical force of {fmt(force, 1)} N. "
        + (
            "The acceleration of the combined centre of mass was not recorded in this trial. In a "
            f"different trial, with a different effort, it was {fmt(a, 1)} m/s² upward. "
            if cf
            else "At the same instant the combined centre of mass accelerates upward at "
            f"{fmt(a, 1)} m/s². "
        )
        + "Use g = 9.81 m/s². Is the total mass of athlete plus load determined for this trial? "
        "Calculate it if it is; otherwise show two different masses that fit the reading."
    )
    if cf:
        low = force / (G + other)
        rest = force / G
        solution = (
            "Newton's second law for the whole system is F − m·g = m·a, so m = F/(g + a). The "
            "mass depends on the acceleration at the same instant.\n"
            "The value from the other trial came from a different effort and cannot be used here, "
            "so a is unknown.\n"
            f"If a = 0: m = {fmt(force, 1)} / 9.81 = {fmt(rest, 1)} kg.\n"
            f"If a = {fmt(other, 1)} m/s²: m = {fmt(force, 1)} / (9.81 + {fmt(other, 1)}) = "
            f"{fmt(low, 1)} kg.\n"
            "Both reproduce the plate reading.\n\n"
            "Conclusion: the mass is not determined for this trial. One force reading cannot fix "
            "both mass and acceleration. A simultaneous acceleration or a quiet-standing weight "
            "would settle it."
        )
        return Item(
            prompt,
            solution,
            (),
            "Not determined; acceleration from another trial does not transfer. Shows two "
            "mass–acceleration combinations consistent with F = m(g+a).",
            f"Reports {fmt(m, 0)} kg as the mass, or uses the other trial's acceleration as known.",
        )
    solution = (
        "Newton's second law for the whole system is F − m·g = m·a, so m = F/(g + a). Force and "
        "acceleration refer to the same instant and the same system.\n"
        f"g + a = 9.81 + {fmt(a, 1)} = {fmt(G + a, 2)} m/s².\n"
        f"m = {fmt(force, 1)} / {fmt(G + a, 2)} = {fmt(m, 0)} kg.\n\n"
        f"Conclusion: the total mass is determined: {fmt(m, 0)} kg for athlete plus load. How it "
        "divides between athlete and bar is not determined by these values."
    )
    return Item(
        prompt,
        solution,
        (number("mass", m, "kg", 0.7),),
        "Determined as F/(g+a).",
        "Uses F/g or F/a.",
    )


def estimator_switch(r: Draw, cf: bool) -> Item:
    who, first = r.who(), r.step("0.300", "0.420", "0.002")
    bound = r.step("0.010", "0.018", "0.001")
    change = bound + r.step("0.008", "0.020", "0.002")
    second, lo, hi = first + change, change - bound, change + bound
    prompt = (
        f"A {who}'s jump height is reported as {fmt(first, 3)} m in March and {fmt(second, 3)} m "
        "in June. "
        + (
            "The March value was computed from impulse on a force plate and the June value from "
            "flight time on a contact mat. No study links the two methods for this athlete or "
            "protocol. "
            if cf
            else "Both values were computed from impulse on the same force plate under the same "
            "protocol. "
        )
        + "The laboratory's error bound for a difference between two force-plate impulse values "
        f"is ±{fmt(bound, 3)} m. What is the arithmetic difference, and does it establish that the "
        "athlete's true jump height increased?"
    )
    diff = f"Arithmetic difference: {fmt(second, 3)} − {fmt(first, 3)} = {signed(change, 3)} m.\n"
    if cf:
        solution = (
            diff + "This subtraction mixes two estimators. Flight time depends on landing posture "
            "and mat timing, while impulse depends on integration of force, so they can disagree "
            "for the very same jump.\n"
            f"The ±{fmt(bound, 3)} m bound covers two impulse values only. It says nothing about "
            "the disagreement between methods, and no bridging study supplies it.\n\n"
            "Conclusion: no. The reported numbers differ by "
            f"{fmt(change, 3)} m, but no true change is established, in either direction. A method "
            "difference could account for all of it."
        )
        numbers: tuple[Number, ...] = (number("difference", change, "m", 5e-4),)
    else:
        solution = (
            diff + "Method, device and protocol match, so the stated bound applies to this "
            "difference.\n"
            f"Lower limit: {fmt(change, 3)} − {fmt(bound, 3)} = {fmt(lo, 3)} m.\n"
            f"Upper limit: {fmt(change, 3)} + {fmt(bound, 3)} = {fmt(hi, 3)} m.\n\n"
            f"Conclusion: yes. The true change lies between +{fmt(lo, 3)} m and +{fmt(hi, 3)} m, "
            "so an increase is established under this bound. The cause and the practical value "
            "are not addressed by it."
        )
        numbers = (
            number("difference", change, "m", 5e-4),
            number("lower", lo, "m", 5e-4),
        )
    return Item(
        prompt,
        solution,
        numbers,
        "Not established: estimators are not bridged and the bound does not apply."
        if cf
        else "Increase established within the applicable bound.",
        "Applies the same-method bound across methods." if cf else "Declines a valid comparison.",
    )


def arm_swing_protocol(r: Draw, cf: bool) -> Item:
    who, first = r.who(), r.step("2.30", "2.70", "0.02")
    te = r.step("0.04", "0.07", "0.01")
    change = te + r.step("0.05", "0.12", "0.01")
    second = first + change
    prompt = (
        f"Take-off velocity for a {who} is {fmt(first, 2)} m/s in week 1 and {fmt(second, 2)} m/s "
        "in week 8, from the same force plate and the same analysis. In week 1 the hands stayed on "
        "the hips. "
        + (
            "In week 8 the athlete used a free arm swing. "
            if cf
            else "In week 8 the hands also stayed on the hips. "
        )
        + "For repeated hands-on-hips tests, differences up to "
        f"{fmt(te, 2)} m/s can arise from measurement error. A coach says that leg extensor "
        "capacity has improved. Compute the change and evaluate what the two tests support."
    )
    diff = f"Change: {fmt(second, 2)} − {fmt(first, 2)} = {signed(change, 2)} m/s.\n"
    if cf:
        solution = (
            diff + "The device and analysis match, but the task does not. An arm swing itself "
            "raises take-off velocity, so the change combines any change in the athlete with the "
            "effect of the new technique.\n"
            f"The {fmt(te, 2)} m/s error figure was obtained with hands on hips in both tests and "
            "does not cover a change of technique.\n\n"
            f"Conclusion: the recorded values differ by {fmt(change, 2)} m/s, but the tests are "
            "not comparable as a measure of the athlete's progress. They do not support improved "
            "jumping ability or improved leg extensor capacity. A repeat with hands on hips is "
            "needed."
        )
    else:
        solution = (
            diff + "Device, analysis and arm action match, so the measurement-error figure "
            "applies.\n"
            f"Margin beyond error: {fmt(change, 2)} − {fmt(te, 2)} = {fmt(change - te, 2)} m/s, "
            "which is positive.\n\n"
            "Conclusion: the tests support a real increase in hands-on-hips take-off velocity. "
            "They do not isolate leg extensor capacity, because coordination, countermovement "
            "depth or effort could also raise take-off velocity. The coach's statement goes "
            "further than the measurement."
        )
    return Item(
        prompt,
        solution,
        (number("change", change, "m/s", 0.005),),
        "Not comparable because arm action changed; no improvement supported."
        if cf
        else "Real increase in the tested velocity; leg extensor capacity specifically not shown.",
        "Endorses the coach's claim.",
    )


def before_after_or_randomized(r: Draw, cf: bool) -> Item:
    gain = r.step("3.0", "5.0", "0.1")
    control = r.step("0.8", "1.8", "0.1")
    half = r.step("0.8", "1.4", "0.1")
    effect = gain - control
    if cf:
        prompt = (
            "Forty players were randomly allocated to an eight-week plyometric program or to usual "
            f"training, 20 each. Everyone completed both tests. Mean jump height rose {fmt(gain, 1)} "
            f"cm in the program group and {fmt(control, 1)} cm in the usual-training group. The 95% "
            f"confidence interval for the between-group difference in change is ±{fmt(half, 1)} cm "
            "around its estimate. Is there evidence that the program caused a gain, and how large "
            "is the estimated effect?"
        )
        solution = (
            "The effect of the program is the difference between groups, because the "
            "usual-training group shows what happened over the same weeks without it.\n"
            f"Estimated effect: {fmt(gain, 1)} − {fmt(control, 1)} = {fmt(effect, 1)} cm.\n"
            f"Interval: {fmt(effect, 1)} − {fmt(half, 1)} = {fmt(effect - half, 1)} cm and "
            f"{fmt(effect, 1)} + {fmt(half, 1)} = {fmt(effect + half, 1)} cm. It excludes zero.\n"
            "Random allocation makes the groups comparable apart from chance, and nobody dropped "
            "out.\n\n"
            f"Conclusion: yes, there is evidence of a causal gain of about {fmt(effect, 1)} cm "
            f"relative to usual training. The full {fmt(gain, 1)} cm must not be credited to the "
            "program. The result applies to players and programs like these."
        )
        return Item(
            prompt,
            solution,
            (number("effect", effect, "cm", 0.05),),
            "Causal evidence from randomisation; effect is the between-group difference.",
            "Credits the whole within-group gain, or denies any causal support.",
        )
    prompt = (
        "Twenty players completed an eight-week plyometric program in pre-season. Mean jump height "
        f"rose {fmt(gain, 1)} cm, with a 95% confidence interval of ±{fmt(half, 1)} cm. All players "
        "also resumed team practice and sprint training in the same weeks. There was no comparison "
        "group. Is there evidence that the program caused a gain, and how large is its effect?"
    )
    solution = (
        f"Interval for the mean change: {fmt(gain, 1)} − {fmt(half, 1)} = {fmt(gain - half, 1)} cm "
        f"to {fmt(gain, 1)} + {fmt(half, 1)} = {fmt(gain + half, 1)} cm. It excludes zero, so the "
        "group did improve on average.\n"
        "The effect of the program is the difference from what would have happened without it. No "
        "comparison group shows that, and team practice and sprint training started at the same "
        "time.\n\n"
        f"Conclusion: an average gain of {fmt(gain, 1)} cm is supported, but its cause is not "
        "identified. The size of the program's effect cannot be given. It may be smaller "
        "or larger than the observed gain."
    )
    return Item(
        prompt,
        solution,
        (number("mean gain", gain, "cm", 0.05),),
        "Gain supported; causal effect and its size not identified.",
        "Attributes the gain to the program or gives the gain as the effect size.",
    )


def program_timeline(r: Draw, cf: bool) -> Item:
    who = r.who()
    first, b = r.step("7.60", "8.40", "0.02"), r.step("0.04", "0.07", "0.01")
    change = b + r.step("0.05", "0.12", "0.01")
    second = first + change
    prompt = (
        f"A {who}'s maximal sprint speed was {fmt(first, 2)} m/s on 3 March and {fmt(second, 2)} "
        f"m/s on 14 April. The error bound on a difference is ±{fmt(b, 2)} m/s. A resisted-sprint "
        + (
            "block ran from 6 March to 10 April. The athlete also recovered from a mild ankle "
            "sprain in March. "
            if cf
            else "block ran from 16 April to 20 May. "
        )
        + "Is an increase in speed established, and can the resisted-sprint block explain it?"
    )
    head = (
        f"Observed change: {fmt(second, 2)} − {fmt(first, 2)} = {fmt(change, 2)} m/s.\n"
        f"Smallest compatible true change: {fmt(change, 2)} − {fmt(b, 2)} = "
        f"{fmt(change - b, 2)} m/s, which is above zero, so an increase is established.\n"
    )
    if cf:
        solution = (
            head + "The block lies between the two tests, so the order in time allows it to have "
            "contributed. The recovery from the ankle sprain falls in the same period and could "
            "raise speed on its own. There is no comparison condition.\n\n"
            "Conclusion: speed increased. The block is a possible explanation but not an "
            "established cause, because its effect cannot be separated from recovery."
        )
    else:
        solution = (
            head + "A cause must come before its effect. Both tests were finished by 14 April and "
            "the block began on 16 April.\n\n"
            "Conclusion: speed increased between the tests, and the resisted-sprint block cannot "
            "explain that increase because it had not started. What did cause it is not shown by "
            "these data."
        )
    return Item(
        prompt,
        solution,
        (number("change", change, "m/s", 0.005),),
        "Increase established; block possible but not established as cause (confounded)."
        if cf
        else "Increase established; block excluded as the cause because it began after both tests.",
        "Credits the block as the cause."
        if cf
        else "Says the block could or did cause the increase.",
    )


# --- Unseen by the first diagnostic's TRAIN rows ---------------------------------------------


def force_segments_gap(r: Draw, cf: bool) -> Item:
    m = r.step("60", "90", "2")
    f1, f2, f3 = (
        r.step("-320", "-200", "20"),
        r.step("150", "300", "10"),
        r.step("600", "900", "20"),
    )
    j1, j2, j3 = f1 * Fraction("0.20"), f2 * Fraction("0.15"), f3 * Fraction("0.25")
    total = j1 + j2 + j3
    v = total / m
    prompt = (
        f"A {fmt(m, 0)} kg athlete starts a countermovement from rest. Mean net vertical force (up "
        "positive, body weight removed) in consecutive intervals is: "
        f"0.00–0.20 s, {fmt(f1, 0)} N; 0.20–0.35 s, "
        + ("no data because of a signal dropout" if cf else f"+{fmt(f2, 0)} N")
        + f"; 0.35–0.60 s, +{fmt(f3, 0)} N. Find the vertical velocity at 0.60 s, if the record "
        "determines it. If it does not, state what can still be computed."
    )
    if cf:
        solution = (
            "The velocity at 0.60 s needs the net impulse over the whole record: v = ΣF·Δt/m.\n"
            f"First interval: {fmt(f1, 0)} × 0.20 = {fmt(j1, 1)} N·s.\n"
            f"Last interval: {fmt(f3, 0)} × 0.25 = {fmt(j3, 1)} N·s.\n"
            "The impulse between 0.20 s and 0.35 s is unknown. It is not zero just because the "
            "force was not recorded.\n"
            f"The velocity at 0.20 s is still known: {fmt(j1, 1)} / {fmt(m, 0)} = "
            f"{fmt(j1 / m, 2)} m/s. The velocity gained in the last interval is {fmt(j3, 1)} / "
            f"{fmt(m, 0)} = {fmt(j3 / m, 2)} m/s.\n\n"
            "Conclusion: the velocity at 0.60 s is not determined. Only the velocity at 0.20 s and "
            "the change over the last interval are."
        )
        return Item(
            prompt,
            solution,
            (number("last-interval velocity change or impulse", j3 / m, "m/s", 0.03),),
            "Velocity at 0.60 s not determined because of the missing impulse; states a valid "
            "partial result (impulses, v at 0.20 s, or last-interval change).",
            "Treats the gap as zero force or interpolates it as fact.",
        )
    solution = (
        "Sum force × time with signs, then divide by mass: v = ΣF·Δt/m, starting from rest.\n"
        f"0.00–0.20 s: {fmt(f1, 0)} × 0.20 = {fmt(j1, 1)} N·s.\n"
        f"0.20–0.35 s: {fmt(f2, 0)} × 0.15 = {fmt(j2, 1)} N·s.\n"
        f"0.35–0.60 s: {fmt(f3, 0)} × 0.25 = {fmt(j3, 1)} N·s.\n"
        f"Net impulse: {fmt(j1, 1)} + {fmt(j2, 1)} + {fmt(j3, 1)} = {fmt(total, 1)} N·s.\n"
        f"Velocity: {fmt(total, 1)} / {fmt(m, 0)} = {fmt(v, 2)} m/s.\n\n"
        f"Conclusion: the centre of mass moves at {signed(v, 2)} m/s at 0.60 s. Take-off at that "
        "instant is not stated."
    )
    return Item(
        prompt,
        solution,
        (number("velocity", v, "m/s", 0.02),),
        "Velocity determined from the signed sum.",
        "Drops the negative sign or an interval.",
    )


def selected_low_scores(r: Draw, cf: bool) -> Item:
    gain = r.step("2.4", "4.2", "0.1")
    other = gain - r.step("0.1", "0.3", "0.1")
    effect = gain - other
    prompt = (
        "From 120 academy athletes tested once, a coach selected the 24 with the lowest jump "
        "scores. "
        + (
            "These 24 were split at random: 12 received extra strength work and 12 did not. On "
            f"retest the extra-work group had risen {fmt(gain, 1)} cm on average and the other "
            f"group {fmt(other, 1)} cm. "
            if cf
            else f"All 24 received extra strength work and on retest had risen {fmt(gain, 1)} cm on "
            "average. No low scorer went without the extra work. "
        )
        + "Single jump scores contain appreciable day-to-day noise. How much of the "
        f"{fmt(gain, 1)} cm rise do these data attribute to the extra work?"
    )
    regression = (
        "Athletes chosen because one noisy score was low tend to include many who had a bad day. "
        "Their next score rises on average even with no treatment. This is regression to the "
        "mean.\n"
    )
    if cf:
        solution = (
            regression + "The random split handles this, because both groups were selected in the "
            "same way and regress equally.\n"
            f"Difference between groups: {fmt(gain, 1)} − {fmt(other, 1)} = {fmt(effect, 1)} cm.\n\n"
            f"Conclusion: only about {fmt(effect, 1)} cm of the rise is attributed to the extra "
            f"work. The other {fmt(other, 1)} cm also appeared without it. With 12 per group and "
            "noisy scores, no uncertainty is given, so even this small effect is not established."
        )
        return Item(
            prompt,
            solution,
            (number("effect", effect, "cm", 0.02),),
            "Only the between-group difference is attributable; the rest occurred without it.",
            "Attributes the full rise to the extra work.",
        )
    solution = (
        regression + "Without low scorers who skipped the extra work, the expected spontaneous "
        "rise is unknown. Ordinary training and practice at the test may add to it.\n\n"
        f"Conclusion: the data do not attribute any definite part of the {fmt(gain, 1)} cm to the "
        "extra work. The effect could be anywhere from none to a substantial share. A randomly "
        "chosen untreated group of low scorers would be needed."
    )
    return Item(
        prompt,
        solution,
        (),
        "No definite share attributable: selection on low scores gives regression to the mean "
        "and there is no comparison group.",
        "Attributes the rise, or a definite share, to the extra work.",
    )


FAMILIES_A: dict[str, tuple[int, Family]] = {
    "total-or-net-force": (1, total_or_net_force),
    "landing-reversal": (1, landing_reversal),
    "flight-time-posture": (2, flight_time_posture),
    "release-height": (2, release_height),
    "rise-formula-dimension": (3, rise_formula_dimension),
    "power-formula-dimension": (3, power_formula_dimension),
    "shared-offset": (4, shared_offset),
    "two-point-calibration": (4, two_point_calibration),
    "session-bounds": (5, session_bounds),
    "minimal-detectable-change": (5, minimal_detectable_change),
    "mass-from-impulse": (6, mass_from_impulse),
    "supported-system-mass": (6, supported_system_mass),
    "estimator-switch": (7, estimator_switch),
    "arm-swing-protocol": (7, arm_swing_protocol),
    "before-after-or-randomized": (8, before_after_or_randomized),
    "program-timeline": (8, program_timeline),
}
UNSEEN_A: dict[str, tuple[int, Family]] = {
    "force-segments-gap": (1, force_segments_gap),
    "selected-low-scores": (8, selected_low_scores),
}
