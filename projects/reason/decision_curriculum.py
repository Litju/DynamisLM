# ruff: noqa: E501, RUF001 - each statement belongs to one public synthetic branch
"""Original decision contrasts for supervision. No generated answer is an input."""

from __future__ import annotations

import re
from dataclasses import replace

from projects.reason.conversation.core import Case, make
from projects.reason.conversation.families_a import FAMILIES_A
from projects.reason.decision_cases import Decision, pair
from projects.reason.decision_panels import branch


def mechanics(i: int) -> tuple[Decision, ...]:
    mass = 48 + 4 * i
    j = 2 * mass
    speed = 4 + i
    peak = 300 + 20 * i
    span = 10 + i
    other = 20 + i
    tag = 21 + 3 * i
    pairs = (
        pair(
            "momentum-owner",
            1,
            f"Two riders start from rest on independent tracks. Rider {tag} received a forward net impulse of {j} N·s. A weigh-in card gives a moving mass of {mass} kg. Loads can differ between riders.",
            f"Determine rider {tag}'s final speed if possible. Otherwise give the forward momentum gained and explain the limitation.",
            "Does the weigh-in identify the required mass?",
            branch(
                f"The card belongs to rider {tag}.",
                "Final speed",
                f"{j} / {mass}",
                2,
                "m/s",
                "The card names the rider who received the impulse. The starting momentum was zero. The net impulse is therefore the rider's final forward momentum. Dividing by the mass of this same moving system gives the speed. The neighboring track supplies no additional force term.",
            ),
            branch(
                f"The card belongs to rider {tag + 1}.",
                "Momentum gained",
                str(j),
                j,
                "N·s",
                "The impulse changes this rider's momentum, but the card describes the neighboring system. Substituting that mass would silently assume the two riders and loads have identical mass. Side-by-side motion is insufficient to justify this.",
                f"the moving mass of rider {tag}",
            ),
            i,
        ),
        pair(
            "collision-boundary",
            1,
            f"Two carts dock and move together. Before docking their signed momenta are +{4 * mass} and −{mass} kg·m/s. Combined mass is {mass} kg. Positive points toward the finish.",
            "Determine the common velocity if possible. If not, give the initial total momentum and explain.",
            "Given the mass and pulse timing, do the initial momenta determine the joint exit velocity?",
            branch(
                "The track actuator applies a pulse entirely after the measured docking interval. Other external impulses vanish.",
                "Exit velocity",
                f"({4 * mass} - {mass}) / {mass}",
                3,
                "m/s",
                "Internal contact impulses cancel for the two-cart system. The actuator operates later, outside the interval. The signed total momentum at entry is therefore also the momentum at exit. The common velocity points toward the finish.",
            ),
            branch(
                "The track actuator applies a pulse of unspecified impulse entirely within the measured docking interval. Other external impulses vanish.",
                "Initial momentum",
                f"{4 * mass} - {mass}",
                3 * mass,
                "kg·m/s",
                "The interaction between carts is internal but the track pulse crosses the system boundary. The initial sum is still known. Equating that sum to the exit momentum would ignore an external impulse.",
                "the signed actuator impulse during docking",
            ),
            i,
        ),
        pair(
            "exit-angle",
            2,
            f"A projectile leaves a ramp at a speed of {2 * speed} m/s in still air. Gravity is 10 m/s² and drag is negligible. The take-off angle is measured above horizontal.",
            "Compute the rise to the apex, or a sharp upper bound if the launch angle is unresolved. Explain which you have.",
            "Does the release record determine a unique apex rise?",
            branch(
                "The angle record reads 30 degrees.",
                "Apex rise",
                f"{speed}² / 20",
                speed * speed / 20,
                "m",
                f"Only the vertical component is lost on the way to the apex. The sine of 30 degrees is one half, so that component is {speed} m/s. With constant gravity the rise equals its square divided by twice gravity. The horizontal component must not enter that square.",
            ),
            branch(
                "The angle record permits any angle from 0 through 90 degrees.",
                "Upper bound",
                f"{2 * speed}² / 20",
                (2 * speed) ** 2 / 20,
                "m",
                "The whole launch speed can be vertical at 90 degrees. This gives the greatest rise, but shallower angles yield smaller vertical components and smaller rises. The value is an attainable ceiling rather than a unique height.",
                "the vertical component of velocity at release or the actual launch angle",
            ),
            i,
        ),
        pair(
            "range-integral",
            2,
            f"During a ball's {span / 10:g} s free flight, its horizontal velocity at launch is {speed} m/s east. Gravity acts vertically. Use east as positive.",
            "Give horizontal displacement or report the known horizontal launch velocity if displacement is unresolved. Justify.",
            "Does multiplying the launch velocity by the flight duration give horizontal displacement?",
            branch(
                "The only aerodynamic force acts vertically throughout the flight.",
                "Displacement",
                f"{speed} × {span / 10:g}",
                speed * span / 10,
                "m",
                "Both the weight and the aerodynamic force have zero horizontal component. The eastward velocity therefore remains constant throughout the measured duration. Integrating it over that duration gives an eastward displacement.",
            ),
            branch(
                "The only aerodynamic force acts horizontally westward throughout the flight with unknown magnitude.",
                "Launch component",
                str(speed),
                speed,
                "m/s",
                "The horizontal launch component is known, but it changes during the flight under the westward force. The launch value cannot be substituted for the time average. Gravity does not resolve the horizontal equation.",
                "the average horizontal velocity over this flight or its time course",
            ),
            i,
        ),
        pair(
            "force-abscissa",
            3,
            f"The shaded area below a force curve has numerical value {peak}. Ordinates are in newtons. Force and displacement, when given, are parallel and positive.",
            "Identify the physical quantity represented by the area and give its value in coherent SI units.",
            "Does this integral represent mechanical work?",
            branch(
                "The horizontal axis is displacement in centimetres.",
                "Work",
                f"{peak} / 100",
                peak / 100,
                "J",
                "The area integrates force with respect to displacement. Convert centimetres to metres before interpreting the product of force and distance in joules. Neither a time history nor a division by duration is needed to obtain work.",
            ),
            branch(
                "The horizontal axis is elapsed time in milliseconds.",
                "Impulse",
                f"{peak} / 1000",
                peak / 1000,
                "N·s",
                "Integrating force over time yields impulse. A millisecond contributes one thousandth of a second. The same numerical area on a displacement plot would have a different physical meaning. The time plot alone does not give work.",
                "the displacement history paired with the forces to compute work",
            ),
            i,
        ),
        pair(
            "ergometer-integration",
            3,
            f"A cyclist pedals for {other} s. The file gives one exact summary of external mechanical power over this entire pedaling interval, {peak} W. A colleague multiplies this by the duration to estimate external work.",
            "Compute what that product implies for the work and assess whether the product identifies the actual work.",
            "Does the wattage times duration identify the work?",
            branch(
                "The summary is the time average over the entire trial.",
                "Work",
                f"{peak} × {other}",
                peak * other,
                "J",
                "The file reports a time average. Power is the rate of doing work. Integrating it over the trial is equivalent to multiplying its time average by the duration of the same interval. The resulting watt-seconds are joules. Constant instantaneous power is unnecessary.",
            ),
            branch(
                "The summary is the highest instantaneous power over the entire trial.",
                "Work ceiling",
                f"{peak} × {other}",
                peak * other,
                "J",
                "The product has the correct units but uses peak power in place of the time average. At every instant the recorded power is at most this peak. The integral cannot exceed the product and can be smaller. Therefore the product is only a ceiling.",
                "the mean power or the full power trace for this interval",
            ),
            i,
        ),
    )
    return tuple(d for g in pairs for d in g)


def measurement(i: int) -> tuple[Decision, ...]:
    base = 90 + 5 * i
    gain = 2 + i
    high = 400 + 40 * i
    n = 10 + i
    vmax = 2 + i
    gap = 8 + 2 * i
    pairs = (
        pair(
            "clock-origin",
            4,
            f"A timing chip logged start and finish at {base} s and {base + 12 + i} s on its own clock. An additive offset is present. Between any synchronizations the clock rate is exactly one second per second.",
            "What is the elapsed time, or what clock difference can be reported if elapsed time is unresolved?",
            "Is the raw timestamp difference a valid duration?",
            branch(
                "The same offset applied across both timestamps.",
                "Elapsed time",
                f"{base + 12 + i} - {base}",
                12 + i,
                "s",
                "Subtracting the two time stamps cancels their common offset. Its absolute magnitude is irrelevant to a duration. The stated clock rate ensures a second of recorded time also corresponds to a second of elapsed time.",
            ),
            branch(
                "A synchronization between the two timestamps added an unknown nonzero step to the offset. It was constant on each side.",
                "Timestamp difference",
                f"{base + 12 + i} - {base}",
                12 + i,
                "s",
                "An accurate clock rate does not remove a jump in the origin. The displayed difference includes the origin shift, which belongs to the clock and not the race. A unique race duration cannot be read off these timestamps.",
                "the signed synchronisation step to subtract",
            ),
            i,
        ),
        pair(
            "calibration-direction",
            4,
            f"A force channel displays {high} N. A zero-intercept linear calibration applies to this channel in this session. Its slope is 1.25.",
            "Calculate the true load and explain how to use the stated slope.",
            "Should the display be divided by the slope?",
            branch(
                "The calibration plots display vertically against true load horizontally.",
                "True load",
                f"{high} / 1.25",
                high * 4 / 5,
                "N",
                "Slope is the vertical change per horizontal change. A unit of true force produces 1.25 units of display. The displayed force is therefore larger than the load. Inverting the calibrated relation requires division.",
            ),
            branch(
                "The calibration plots true load vertically against display horizontally.",
                "True load",
                f"{high} × 1.25",
                high * 5 / 4,
                "N",
                "Here true force is the vertical variable, so the fitted mapping already runs from the display to the desired quantity. Each unit on the display represents 1.25 units of true force. Division would reverse the mapping a second time.",
            ),
            i,
        ),
        pair(
            "error-polarity",
            5,
            f"A dynamometer reports {high} N. Its signed error is in the closed interval from −{gain} N through +{2 * gain} N. A coach proposes a ceiling of {high + gain} N for the true force.",
            "Find the greatest compatible true force. Does the reading plus the smaller error magnitude suffice as an upper bound?",
            "Is the reading plus the smaller error magnitude an upper bound?",
            branch(
                "The convention defines error as display minus true force.",
                "Maximum force",
                f"{high} + {gain}",
                high + gain,
                "N",
                "Rearrange the convention to get true force as display minus error. The most negative error maximizes the true value at a fixed display. Subtracting that negative value increases the reading by the smaller magnitude. This is the sharp ceiling.",
            ),
            branch(
                "The convention defines error as true force minus display.",
                "Maximum force",
                f"{high} + {2 * gain}",
                high + 2 * gain,
                "N",
                "The error must be added to the display under this convention. Its positive endpoint gives the greatest compatible force. Using the magnitude of the negative endpoint instead would put the proposed ceiling below a possible true value.",
            ),
            i,
        ),
        pair(
            "uncertain-ratio",
            5,
            f"A runner covers exactly {vmax * n} m. The clock's elapsed-time reading is {n} s. The admissible true time ranges from {n} to {n + 2} s inclusive. There is no other uncertainty.",
            "Calculate the greatest possible mean speed. Is exceeding the stated speed threshold possible?",
            "Can the mean speed strictly exceed the threshold?",
            branch(
                f"The threshold is {vmax - 0.01:.2f} m/s.",
                "Upper speed",
                f"{vmax * n} / {n}",
                vmax,
                "m/s",
                "With a fixed positive distance, a shorter duration gives a larger speed. The shortest admissible duration is included, so the upper speed is attainable and exceeds the threshold. That establishes possibility, not a guarantee.",
            ),
            branch(
                f"The threshold is {vmax:.2f} m/s.",
                "Upper speed",
                f"{vmax * n} / {n}",
                vmax,
                "m/s",
                "Larger durations decrease the quotient. The shortest allowed duration puts the speed exactly at the threshold. Equality is achievable but no admissible duration allows a value strictly above it.",
            ),
            i,
        ),
        pair(
            "bound-or-typical",
            5,
            f"On a balance test, a reading increased from {base} to {base + gap} N. The validation note for this comparison lists {gap - 1} N for the size of the error in the signed difference.",
            "Calculate the reported change. Does the validation guarantee that the true change is positive?",
            "Is a true increase guaranteed?",
            branch(
                "This entry is the greatest possible absolute error of the difference.",
                "Reported change",
                f"{base + gap} - {base}",
                gap,
                "N",
                f"The bound already refers to the difference, so it is used once. Even the adverse error of {gap - 1} N leaves a positive change of 1 N. The direction is guaranteed under this bound. It does not establish why the value changed.",
            ),
            branch(
                "This entry is the typical error, defined as the standard deviation of the difference error.",
                "Reported change",
                f"{base + gap} - {base}",
                gap,
                "N",
                "A standard deviation describes spread rather than a maximum. A larger error can occur, so the sign of the true change is not guaranteed. No definite inference about improvement follows from comparing a difference with one standard deviation.",
                "a valid worst-case bound small enough to protect the sign",
            ),
            i,
        ),
        pair(
            "lower-display-limit",
            4,
            f"A digital load meter displays {base} N. The instrument returns the greater of its programmed floor and the actual load, with no rounding and no other error. True load is nonnegative.",
            "Give the largest possible true load. Can a single exact load be inferred?",
            "Does the display uniquely determine the true load?",
            branch(
                f"The programmed floor is {base - 1} N.",
                "Greatest load",
                str(base),
                base,
                "N",
                "The reading is strictly above the floor. A force below the floor would have displayed the floor itself, and any higher load displays its own value. Thus only a single true force fits.",
            ),
            branch(
                f"The programmed floor is {base} N.",
                "Greatest load",
                str(base),
                base,
                "N",
                "A floor clips small inputs upward. All forces from zero through this reading give the same display. This makes the reading an upper limit on force, not a lower limit, and the exact load is unresolved.",
                "a reading from a range that resolves the low forces",
            ),
            i,
        ),
    )
    return tuple(d for g in pairs for d in g)


def inference(i: int) -> tuple[Decision, ...]:
    m = 60 + 5 * i
    day = 3 + i
    n = 16 + 2 * i
    x = 200 + 10 * i
    h = 30 + i
    s = 1 + i
    pairs = (
        pair(
            "ratio-inversion",
            6,
            f"A rower generated {5 * m} W. A normalized power of 5 W/kg also appears in the file. The normalization always uses each subject's own body mass.",
            "Infer this rower's mass if possible. Otherwise report the known power and explain.",
            "Do the power entries determine this rower's mass?",
            branch(
                f"The relative value normalizes that exact power observation for rower {day}.",
                "Body mass",
                f"{5 * m} / 5",
                m,
                "kg",
                "The relative value is the recorded absolute power divided by the body mass for this person. Both entries refer to the same power generation. Dividing watts by watts per kilogram cancels the power units and leaves the requested mass.",
            ),
            branch(
                f"The absolute value describes rower {day} and the relative value describes rower {day + 1} in the same test.",
                "Recorded power",
                str(5 * m),
                5 * m,
                "W",
                "The absolute power is available for the person of interest. The other score combines a different person's power and mass. Even though dividing would yield kilograms, those kilograms would not represent the requested body mass.",
                "the normalized value from the same rower and effort",
            ),
            i,
        ),
        pair(
            "lever-equilibrium",
            6,
            f"A horizontal lever is in static equilibrium. A downward force of {x} N acts 0.30 m to the right of the pivot. A muscle pulls perpendicularly upwards on that side. Ignore lever weight and any pivot torque.",
            "Calculate muscle force if possible. Otherwise state the external force and explain which geometry is needed.",
            "Does the record identify the muscle force?",
            branch(
                "The muscle insertion is 0.10 m from the pivot.",
                "Muscle force",
                f"{x} × 0.30 / 0.10",
                3 * x,
                "N",
                "The external load tends to rotate the lever clockwise while the muscle creates a counterclockwise moment. Balance requires equal moment magnitudes. The insertion distance is the perpendicular moment arm and is a third of the external arm. Force must scale inversely.",
            ),
            branch(
                "The tendon length is 0.10 m. The insertion is somewhere along the lever.",
                "External force",
                str(x),
                x,
                "N",
                "The load and its moment arm determine the opposing moment needed for equilibrium. Tendon length is not a location measured from the pivot. Substituting that length as a moment arm would choose a muscle force without evidence.",
                "the pivot-to-insertion distance along the lever",
            ),
            i,
        ),
        pair(
            "sampling-band",
            7,
            f"A target peak force of {x + 50 + i} N was reported with a filter cutoff of 20 Hz. A second visit reports {x} N. All processing details match apart from the cutoff being checked. The comparison protocol requires identical cutoffs.",
            "State the signed second-minus-first difference. Is a direct comparison allowed by this rule?",
            "Do the two peaks qualify for direct comparison under the stated processing rule?",
            branch(
                "The second signal was analysed with a cutoff of 20 cycles per second.",
                "Peak difference",
                f"{x} - {x + 50 + i}",
                -50 - i,
                "N",
                "One cycle per second is one hertz. The two cutoffs therefore agree, even though their labels differ. The reported peak was lower at the second visit under matched processing. This comparison alone does not identify a cause.",
            ),
            branch(
                "The second signal was analysed with a cutoff of 20 cycles per minute.",
                "Peak difference",
                f"{x} - {x + 50 + i}",
                -50 - i,
                "N",
                "The displayed number is identical but the second frequency is only one third of a hertz. Filtering can alter a peak. The subtraction describes the files, while interpreting it as a matched change would violate the protocol.",
                "peaks recomputed at the same cutoff",
            ),
            i,
        ),
        pair(
            "body-position",
            7,
            f"An isometric force archive contains {x} N from visit one and {x + 15 + i} N from visit two. Visit one used 60 degrees of knee flexion relative to a straight knee. The protocol requires matching knee position and all other settings agree.",
            "Quantify the recorded difference and assess whether joint position is matched.",
            "Are the knee positions equivalent?",
            branch(
                "Visit two recorded an internal angle of 120 degrees, with 180 degrees denoting straight.",
                "Recorded difference",
                f"{x + 15 + i} - {x}",
                15 + i,
                "N",
                "Convert the second convention to flexion by subtracting the internal angle from 180 degrees. The result is 60 degrees. Both records target the same position. The change is descriptive, with no error limits specified.",
            ),
            branch(
                "Visit two recorded an internal angle of 60 degrees, with 180 degrees denoting straight.",
                "Recorded difference",
                f"{x + 15 + i} - {x}",
                15 + i,
                "N",
                "Subtracting the second internal angle from 180 degrees gives 120 degrees of flexion. The nominal sixties thus refer to different postures. The arithmetic difference is defined but it cannot isolate a strength change at the same angle.",
                "a second trial at 60 degrees of flexion",
            ),
            i,
        ),
        pair(
            "period-separation",
            8,
            f"Each of {n} athletes does session A once and session B once. Overall mean distances are {h} m under A and {h + s} m under B. A common unknown period effect adds to the second session. Assume a fixed additive treatment effect, no other time effects, exact outcomes and no carryover.",
            "Find the observed B minus A difference. Does it isolate the treatment effect in this model?",
            "Does the period contribution cancel in the mean contrast?",
            branch(
                f"{n // 2} athletes used order AB and {n // 2} used BA.",
                "Mean contrast",
                f"{h + s} - {h}",
                s,
                "m",
                "Every person contributes to both means. Their individual baselines cancel. Equal numbers receive each treatment second, so the common period contribution enters the two means equally. Under the stated additive assumptions the contrast isolates the treatment effect.",
            ),
            branch(
                f"{n // 2 + 1} athletes used order AB and {n // 2 - 1} used BA.",
                "Mean contrast",
                f"{h + s} - {h}",
                s,
                "m",
                "Within-person comparisons remove stable baselines. However B receives the second-period contribution more often than A. The overall mean contrast can combine treatment and period effects. Summaries by treatment alone cannot separate them.",
                "the period effect or the two order-specific mean contrasts",
            ),
            i,
        ),
        pair(
            "transport-condition",
            8,
            f"A randomized study reports an average training effect of +{s} cm for adult novices and +{s + 2} cm for experienced adults. Treat these stratum effects as exact and applicable within their named strata. A target group includes {n} adult novices and {n} other people.",
            "Compute the target group's mean effect if supported. Otherwise give the effect for the known novice stratum and state what else is needed.",
            "Can the mean effect for this whole target group be calculated from the supplied effects?",
            branch(
                f"The other {n} are experienced adults.",
                "Target effect",
                f"({s} + {s + 2}) / 2",
                s + 1,
                "cm",
                "Both strata in the target group have applicable effects. Equal numbers make their population weights one half each. The mean is an aggregate effect under the supplied transport assumptions and need not equal any individual's change.",
            ),
            branch(
                f"The other {n} are experienced adolescents.",
                "Adult novice effect",
                str(s),
                s,
                "cm",
                "The novice estimate applies to the adult novices. Matching experience alone does not put the younger participants in the experienced adult stratum. Equal weights specify how to combine two effects but cannot supply an absent one.",
                "an applicable effect for the experienced adolescents",
            ),
            i,
        ),
    )
    return tuple(d for g in pairs for d in g)


def _worked(c: Case) -> Case:
    """Keep unrounded operands in follow-on calculations without changing historical targets."""
    item = c.item
    text = item.solution
    if c.family == "total-or-net-force":
        impulse = item.numbers[0].value
        text = re.sub(r"Δv = [\d.]+ N·s /", f"Δv = {impulse} N·s /", text)
        text = re.sub(r"Mean net force: .*", "Mean net force: F_net = F_total − m·g.", text)
        text = re.sub(
            r"J = [\d.]+ N × ([\d.]+) s = [\d.]+ N·s", rf"J = F_net × \1 s = {impulse} N·s", text
        )
        text = re.sub(r"v_end = ([−+\d.]+) \+ [\d.]+ =", r"v_end = \1 + J/m ≈", text)
    elif c.family == "rise-formula-dimension":
        text = re.sub(r"Rise: h = [\d.]+² /", "Rise: h = (J/m)² /", text)
    elif c.family == "minimal-detectable-change":
        text = re.sub(r"1.96 × [\d.]+ =", "1.96 × √(2) × typical error ≈", text)
    return replace(c, item=replace(item, solution=text))


def retention() -> tuple[Case, ...]:
    """New all-native draws from established training lineages, never archived completions."""
    return tuple(
        _worked(c)
        for i in range(4)
        for f in (
            "total-or-net-force",
            "flight-time-posture",
            "rise-formula-dimension",
            "minimal-detectable-change",
        )
        for c in make(f, *FAMILIES_A[f], f"res965-retain-{i}")
    )


def _render(d: Decision, other: Decision, draw: int, ordinal: int) -> Decision:
    """Use identical record inventories across siblings on the binding exercises."""
    item = d.case.item
    question, answer = item.prompt, item.solution
    if draw in (1, 3, 4, 6):
        first = (draw in (1, 6)) != bool(ordinal % 2)
        selected = (d.case.variant == "base") == first
        key = "L" if selected else "R"
        records = (d, other) if selected else (other, d)
        request = question.removeprefix(f"{d.observations} {d.premise.statement} ")
        question = (
            f"{d.observations}\nTwo independent records share that setup.\n"
            f"L. {records[0].premise.statement}\nR. {records[1].premise.statement}\n"
            f"Use only record {key}. {request}"
        )
        answer = f"Record {key} controls the calculation. {d.premise.statement}\n\n{answer}"
    if draw in (2, 4):
        # Cross the proposal with record position so the selected letter cannot give the verdict.
        proposed = (draw == 2) != bool((ordinal // 2) % 2)
        response = "yes" if proposed else "no"
        warranted = (d.case.variant == "base") == proposed
        question += f" A colleague answers “{response}” to the question “{d.question}” Assess that answer in your explanation."
        verdict = "supported" if warranted else "unsupported"
        answer += f"\n\nThe proposed {response} is {verdict} by the stated evidence."
    return replace(d, case=replace(d.case, item=replace(item, prompt=question, solution=answer)))


def targeted(extra: tuple[str, ...]) -> tuple[Decision, ...]:
    result = []
    for i in range(8):
        candidates = mechanics(i) + measurement(i) + inference(i)
        for start in range(0, len(candidates), 2):
            left, right = candidates[start : start + 2]
            if i == 7 and left.case.family not in extra:
                continue
            for x, y in ((left, right), (right, left)):
                result.append(_render(x, y, i, start // 2))
    return tuple(result)
