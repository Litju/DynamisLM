"""Original internal exercises. Each entry introduces a different problem or constraint."""

from collections.abc import Iterator
from pathlib import Path

from dynamislm.external_load.metrics import calculate_relative_distance
from dynamislm.external_load.registry import METER, MINUTE
from projects.football.corpus import Row, lesson
from projects.football.corpus_sources import GYM, WHITE, mechanics
from projects.harness.ledger import canonical


def general() -> Iterator[Row]:
    entries = [
        (
            "editing",
            "Make 'The gate was locked by Noor' active. Keep the tense and give only the sentence.",
            "Noor locked the gate.",
        ),
        (
            "scope",
            "Does 'not every lamp is on' mean every lamp is off? Give a counterexample.",
            (
                "No. Imagine two lamps, one lit and one dark. The dark lamp makes the "
                "original statement true, while the lit one disproves the proposed "
                "interpretation."
            ),
        ),
        (
            "coreference",
            "Sam called Jo after they reached the station. Whose arrival is certain?",
            (
                "The pronoun is ambiguous. It could refer to Sam, Jo, or both. Name the "
                "person or group that arrived before assigning the arrival to anyone."
            ),
        ),
        (
            "json",
            (
                "Encode a missing price and a stock count of zero as a JSON object with "
                "keys price and stock. No prose."
            ),
            canonical(dict(price=None, stock=0)).decode(),
        ),
        (
            "filter",
            (
                "Keep the first occurrence of each lowercase word in 'moss ash moss elm "
                "ash'. Join with a slash."
            ),
            "/".join(dict.fromkeys("moss ash moss elm ash".split())),
        ),
        (
            "logic-proof",
            "Every red tile is square. Some square tiles are cracked. Must a red tile be cracked?",
            (
                "No. Take a red intact square and a blue cracked square. Both premises "
                "hold and there is no cracked red tile. The two premises need not "
                "describe the same square."
            ),
        ),
        (
            "aliasing",
            (
                "In Python, why does a = [[0]] * 3 followed by a[0].append(2) affect all "
                "rows? Give a fix."
            ),
            (
                "List multiplication repeats references to one inner list. Appending "
                "mutates that shared list. Build each row separately with a = [[0] for _ "
                "in range(3)] so changing one row leaves the others alone."
            ),
        ),
        (
            "boundary",
            "Write Python to get the last item or None for an empty list. Preserve a final zero.",
            (
                "def last(items):\n    return items[-1] if items else None\n\nThe "
                "condition checks the list itself. A nonempty list ending in zero "
                "returns zero."
            ),
        ),
        (
            "trace",
            "Trace Python divmod(-7, 3) and explain the sign.",
            (
                f"Python returns {divmod(-7, 3)}. Floor division rounds down to -3. The "
                "remainder is 2 because -3 * 3 + 2 = -7. A nonzero remainder has the "
                "divisor's sign."
            ),
        ),
        (
            "fractions",
            (
                "A tank is half full. One third of the water is removed, then one "
                "quarter of the tank capacity is added. What fraction is full?"
            ),
            (
                "Removing one third of a half takes out one sixth of capacity. One third "
                "remains. Adding one quarter gives four twelfths plus three twelfths, or "
                "seven twelfths full."
            ),
        ),
        (
            "geometry",
            "A rectangle has perimeter 20. Is its area determined? Show why.",
            (
                "No. The side lengths sum to 10. A 1 by 9 rectangle has area 9, while a "
                "4 by 6 rectangle has area 24. Both satisfy the perimeter constraint."
            ),
        ),
        (
            "revision",
            "Draft a one-sentence notice that the library opens at noon on Monday.",
            "The library opens at noon on Monday.",
        ),
        (
            "state",
            "Start with a queue containing A then B. Add C and remove the front. What remains?",
            "B, C",
        ),
        (
            "translation",
            "Translate 'The keys are on the table' into French, with no commentary.",
            "Les clés sont sur la table.",
        ),
        (
            "evidence",
            (
                "A note says the meeting moved from Tuesday to Thursday. Summarise it "
                "and say whether the venue changed."
            ),
            (
                "The meeting moved to Thursday from Tuesday. The note gives no "
                "information about a venue change."
            ),
        ),
        (
            "constraints",
            (
                "List the even positive divisors of 36 in decreasing order as "
                "comma-separated digits without spaces."
            ),
            ",".join(str(x) for x in range(36, 0, -2) if 36 % x == 0),
        ),
    ]
    follow = {
        "revision": ("Change only the day to Friday.", "The library opens at noon on Friday."),
        "state": (
            "Now move the front to the back and add D. Reply with the queue only.",
            "C, B, D",
        ),
    }
    for name, q, a in entries:
        r = lesson(
            "train",
            "general-" + name,
            "retention",
            "general",
            "synthetic",
            q,
            a,
            objective="retention",
        )
        if name in follow:
            u, v = follow[name]
            r["messages"].extend([dict(role="user", content=u), dict(role="assistant", content=v)])
        yield r


def science(anchors: Row, projects: Path) -> Iterator[Row]:
    white = anchors[WHITE]
    one, two = (white["groups"][k] for k in ("1", "2"))
    gym = anchors[GYM]
    trial = anchors["PMC7824153-2"]
    rugby = anchors["PMC5969005-1"]
    for key, family, q, a in [
        (
            WHITE,
            "cmj",
            (
                f"White {white['doi']} has {one['n']} and {two['n']} jump trials in "
                "condition codes 1 and 2. Is the difference in their medians a paired "
                "response?"
            ),
            (
                "No. The unit counted is a trial. The two summaries do not show which "
                "trials belong to the same person. Recover the participant mapping and "
                "condition definitions, check missing conditions, then define how to "
                "summarise repeated efforts within each person before estimating a "
                "paired response."
            ),
        ),
        (
            GYM,
            "landmine",
            (
                f"Our summary of {gym['groups']['landmine']['n']} provider-derived "
                f"landmine repetitions from {gym['doi']} has median concentric peak "
                f"velocity of {gym['groups']['landmine']['p05_p50_p95'][1]} m/s. Can this "
                "stand for an athlete's typical free squat?"
            ),
            (
                "Keep the value as a pooled repetition summary for the landmine test. "
                "Athletes contributing more repetitions can have more influence. A free "
                "squat also changes the movement constraints. To describe one athlete, "
                "obtain linked trials for that athlete under the intended protocol and "
                "retain the provider and processing method."
            ),
        ),
        (
            "PMC7824153-2",
            "cmj",
            (
                f"Table 2 of {trial['doi']} reports jump height SEM {trial['cells'][5]} "
                f"cm for {trial['scope']}. A coach proposes using that number as a "
                "week-to-week improvement threshold. What evidence is missing?"
            ),
            (
                "The SEM describes measurement error under the within-session design. "
                "Between-day variation may include setup changes and day-to-day "
                "fluctuations that this design does not estimate. Obtain repeatability "
                "across the intended interval under matched conditions. A worthwhile "
                "improvement also needs an independent practical criterion."
            ),
        ),
        (
            "PMC5969005-1",
            "cmj",
            (
                f"Table 1 of {rugby['doi']} reports mean jump height {rugby['cells'][3]} "
                f"cm and SD {rugby['cells'][4]} cm for {rugby['scope']}. Can the SD "
                "quantify a single football player's measurement noise?"
            ),
            (
                "That spread describes the study group. It can include differences "
                "between people as well as measurement variation. A within-player error "
                "estimate requires repeated measurements and an analysis that separates "
                "within-person variation. The rugby sample also cannot establish a "
                "professional football reference distribution."
            ),
        ),
    ]:
        yield lesson(
            "train",
            key,
            "measurement",
            family,
            "literature" if key.startswith("PMC") else "empirical_summary",
            q,
            a,
            anchor=key,
            objective="knowledge",
        )
    first = mechanics(projects, 70, 0.32, 0.25)
    second = mechanics(projects, 70, 0.32, 0.4)
    yield lesson(
        "train",
        "equal-impulse",
        "biomechanics",
        "cmj",
        "biosyngen",
        (
            "In each of two trials a 70 kg point mass starts from rest. Only upward "
            "support and downward gravity of 9.80665 m/s² act along the vertical axis. "
            f"The constant support forces are {first['force']:.6f} N for 250 ms and "
            f"{second['force']:.6f} N for 400 ms. Compare final speeds to four decimals."
        ),
        (
            "Convert the durations to 0.25 s and 0.40 s. Subtract the same weight of "
            f"{70 * 9.80665:.4f} N from each support force before multiplying by duration. "
            f"The net impulses are {first['impulse']:.3f} and {second['impulse']:.3f} "
            f"N·s. Dividing each by 70 kg gives {first['velocity']:.4f} and "
            f"{second['velocity']:.4f} m/s, equal to the precision shown. The larger "
            "force acts for less time. Equal final speeds do not determine the force "
            "history."
        ),
        objective="reasoning",
        simulation=[first, second],
    )
    for valid in (True, False):
        duration = "15 valid minutes" if valid else "an unknown valid duration"
        q = (
            f"A tracker recorded 600 m in 5 valid minutes, then 900 m over {duration}. "
            "The intervals do not overlap. Request a combined distance rate if identified."
        )
        if valid:
            rate = calculate_relative_distance(
                1500.0, 20.0, distance_unit=METER, duration_unit=MINUTE
            )
            yield lesson(
                "train",
                "pooled-rate",
                "external_load",
                "exposure",
                "registered",
                q,
                (
                    "Sum the distances to get 1500 m and the valid durations to get 20 "
                    f"min. The combined rate is {rate:g} m/min. An unweighted average of "
                    "segment rates would give each segment equal influence despite the "
                    "different exposures. The combined value cannot locate peak efforts."
                ),
                objective="reasoning",
            )
        else:
            yield lesson(
                "train",
                "pooled-rate",
                "external_load",
                "exposure",
                "registered",
                q,
                (
                    "The two distances sum to 1500 m. The first interval has a known "
                    "exposure, but using it for both distances would assign the second "
                    "interval no time. Request its valid duration before calculating a "
                    "combined rate."
                ),
                objective="reasoning",
            )


def pipeline() -> Row:
    calls = []
    messages = [
        dict(
            role="user",
            content=(
                "Two nonoverlapping spells of valid exposure cover 420 m in 6 min and "
                "990 m in 9 min. Request the registered rate for the first spell and "
                "then the whole exposure. Explain why the combined rate differs."
            ),
        )
    ]
    for d, t in [(420, 6), (1410, 15)]:
        rate = calculate_relative_distance(
            float(d), float(t), distance_unit=METER, duration_unit=MINUTE
        )
        call = dict(name="relative_distance", arguments=dict(distance_m=d, valid_minutes=t))
        receipt = dict(
            operation="dynamislm:registered-operation:duration-normalized-distance@1.0.0",
            value=rate,
            unit="m/min",
        )
        calls.append(receipt)
        messages.extend(
            [
                dict(
                    role="assistant",
                    content="<tool_call>\n" + canonical(call).decode() + "\n</tool_call>",
                ),
                dict(role="tool", content=canonical(receipt).decode()),
            ]
        )
    messages.append(
        dict(
            role="assistant",
            content=(
                f"The first spell averaged {calls[0]['value']:g} m/min. Adding both "
                "distances and both valid durations gives 1410 m across 15 min, or "
                f"{calls[1]['value']:g} m/min. The longer second spell covers more "
                "distance per minute and raises the overall average. Neither average "
                "identifies the fastest instant."
            ),
        )
    )
    tools = [
        dict(
            type="function",
            function=dict(
                name="relative_distance",
                description="Registered distance per minute of valid exposure.",
                parameters=dict(
                    type="object",
                    properties={k: dict(type="number") for k in ("distance_m", "valid_minutes")},
                    required=["distance_m", "valid_minutes"],
                    additionalProperties=False,
                ),
            ),
        )
    ]
    return dict(
        messages=messages,
        tools=tools,
        role="train",
        lineage="pooled-rate",
        objective="tools",
        domain="external_load",
        family="exposure",
        origin="registered",
        view="sequential-rate",
    )
