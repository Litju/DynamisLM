# ruff: noqa: E501, RUF001 - each line is an authored scientific statement
"""Public paired evidence decisions. Only visible() crosses the inference boundary."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from projects.reason.contracts import Assumption, Finding
from projects.reason.conversation.core import Case, Item, Number, verify

VERSION = "reason-evidence-decisions/1.0.0"


@dataclass(frozen=True)
class Decision:
    case: Case
    observations: str
    premise: Assumption
    question: str
    decision: Finding
    missing: str
    procedure: str

    def visible(self, focused: bool = False) -> dict[str, object]:
        if not focused:
            return self.case.visible()
        text = (
            f"{self.observations} {self.premise.statement} {self.question} "
            "Give your decision and the decisive evidence in one or two sentences."
        )
        return {"id": self.case.id, "messages": [{"role": "user", "content": text}]}


@dataclass(frozen=True)
class Branch:
    evidence: str
    procedure: str
    result: Number
    conclusion: str
    missing: str = ""


def pair(
    family: str,
    domain: int,
    observations: str,
    full: str,
    focus: str,
    left: Branch,
    right: Branch,
    draw: int = 0,
) -> tuple[Decision, Decision]:
    """The alternative answer is an explicit foil, never a positive training target here."""
    name = f"{family}/{draw}"
    if left.evidence == right.evidence or left.conclusion == right.conclusion:
        raise ValueError("counterfactual must change evidence and conclusion")

    def assemble(variant: str, branch: Branch, foil: Branch) -> Decision:
        prompt = f"{observations} {branch.evidence} {full}"
        answer = f"{branch.procedure} {branch.conclusion}"
        if branch.missing:
            answer += f" To go further we need {branch.missing}."
        item = Item(prompt, answer, (branch.result,), branch.conclusion, foil.conclusion)
        key = hashlib.sha256(f"{VERSION}/{name}/{variant}".encode()).hexdigest()[:12]
        case = Case(key, domain, family, name, variant, item)
        verify(case)
        return Decision(
            case,
            observations,
            Assumption("condition", branch.evidence),
            focus,
            Finding(branch.conclusion),
            branch.missing,
            branch.procedure,
        )

    return assemble("base", left, right), assemble("counterfactual", right, left)


def probe() -> tuple[Decision, ...]:
    """Numbers, decision and principal unsupported inference stay in the offline rubric."""
    pairs = (
        pair(
            "contact-accounting",
            1,
            "A 60 kg skater is at rest immediately before contact 6. During contact 6 the forward push supplies +150 N·s. A braking impulse of −30 N·s is also listed. These are the only possible horizontal sources and the brake can vary between contacts.",
            "Find the final velocity for contact 6, or quantify the push contribution if that velocity is not determined. Explain.",
            "Is the net horizontal impulse for contact 6 determined?",
            Branch(
                "The brake entry covers contact 6 in full.",
                "The signed impulse gives (150 - 30) / 60 = 2 m/s forward.",
                Number("final", 2, "m/s", 0.01),
                "Both entries belong to contact 6 so they determine final velocity.",
            ),
            Branch(
                "The brake entry covers contact 5 in full.",
                "The push alone contributes 150 / 60 = 2.5 m/s forward.",
                Number("push contribution", 2.5, "m/s", 0.01),
                "A different contact cannot supply the braking impulse for this one.",
                "the brake impulse during contact 6",
            ),
        ),
        pair(
            "moving-platform",
            2,
            "An athlete leaves a lift with upward speed 2.4 m/s relative to its deck. A building-mounted camera reports the lift rising at 0.6 m/s. Ignore drag after release. Take g = 10 m/s².",
            "Find the apex rise above the release point in the building frame if possible. Otherwise state the known relative launch speed and explain.",
            "Does the record determine the vertical launch velocity in the building frame?",
            Branch(
                "The camera speed is an average over the previous second and the lift accelerates with an unspecified profile.",
                "Only the relative speed of 2.4 m/s is fixed.",
                Number("relative launch", 2.4, "m/s", 0.01),
                "An average lift velocity does not specify the instantaneous launch transformation.",
                "the deck velocity at release",
            ),
            Branch(
                "The camera speed is instantaneous at release.",
                "Vertical launch speed is 2.4 + 0.6 = 3 m/s. Rise is 9 / 20 = 0.45 m.",
                Number("rise", 0.45, "m", 0.005),
                "Adding the simultaneous velocities gives the building-frame launch condition.",
            ),
        ),
        pair(
            "angular-convention",
            3,
            "A rigid crank of radius 0.25 m rotates steadily. A display shows 12 for its angular rate. A technician used 12 × 0.25 to get rim speed.",
            "Calculate rim speed in m/s and assess the calculation. Use π = 3.1416.",
            "Is multiplying the displayed number directly by radius dimensionally and numerically sufficient for m/s?",
            Branch(
                "The configuration stores radians per second.",
                "12 × 0.25 = 3 m/s.",
                Number("rim speed", 3, "m/s", 0.01),
                "The rate already uses radians per second.",
            ),
            Branch(
                "The configuration stores revolutions per second.",
                "One revolution is 2π radians. Rim speed is 12 × 2 × 3.1416 × 0.25 = 18.8496 m/s.",
                Number("rim speed", 18.8496, "m/s", 0.05),
                "The direct product misses the conversion from turns to radians.",
            ),
        ),
        pair(
            "affine-zero",
            4,
            "A linear transducer displays 820 N. Its gain is exactly 1.02 displayed N per true N. An unloaded display value of 4 N was logged. The offset may reset on each power cycle.",
            "Recover true force or, if it is ambiguous, report the display and explain the obstacle.",
            "Can the logged offset be used to identify true force?",
            Branch(
                "The unloaded test was in the preceding cycle. Offset is constant within each cycle.",
                "The recorded display is 820 N.",
                Number("display", 820, "N", 0.1),
                "The earlier zero need not apply after a reset.",
                "the current cycle's offset",
            ),
            Branch(
                "The unloaded test was in the measurement cycle. Offset is constant within each cycle.",
                "Subtract the offset before dividing. (820 - 4) / 1.02 = 800 N.",
                Number("force", 800, "N", 0.1),
                "Gain and the applicable zero determine true force.",
            ),
        ),
        pair(
            "asymmetric-envelope",
            5,
            "An athlete's first force display was 620 N and the second 643 N. The first display minus truth ranges from −6 to +4 N. The two errors can take any allowed combination including endpoints.",
            "Find the smallest true increase consistent with the displays and decide whether the increase must exceed 10 N.",
            "Does the evidence guarantee a true increase greater than 10 N?",
            Branch(
                "For the second display, display minus truth lies between −2 and +7 N.",
                "For the smallest change use the second minimum and first maximum true values. (643 - 7) - (620 + 6) = 10 N.",
                Number("minimum", 10, "N", 0.01),
                "Equality at 10 N is possible so strict exceedance is not guaranteed.",
            ),
            Branch(
                "For the second display, display minus truth lies between −2 and +6 N.",
                "For the smallest change use the second minimum and first maximum true values. (643 - 6) - (620 + 6) = 11 N.",
                Number("minimum", 11, "N", 0.01),
                "Even the minimum exceeds 10 N.",
            ),
        ),
        pair(
            "coupled-errors",
            5,
            "Two sprint times read 5.20 s and 5.14 s. Each reading equals truth plus timing error. The absolute error for each is bounded by 0.04 s. Treat the bounds as inclusive.",
            "Determine the largest possible true second time minus true first time and whether a faster second sprint is established.",
            "Can we conclude that the second sprint truly took less time?",
            Branch(
                "Calibration shows that first error minus second error has an attainable maximum of 0.05 s.",
                "True difference is displayed difference plus first error minus second error. 5.14 - 5.20 + 0.05 = -0.01 s.",
                Number("largest", -0.01, "s", 0.001),
                "The second duration must be shorter.",
            ),
            Branch(
                "Calibration shows that first error minus second error has an attainable maximum of 0.06 s.",
                "True difference is displayed difference plus first error minus second error. 5.14 - 5.20 + 0.06 = 0 s.",
                Number("largest", 0, "s", 0.001),
                "Equal durations are possible, so a faster sprint is not established.",
            ),
        ),
        pair(
            "pooled-work",
            6,
            "Two cyclists on a tandem deliver 4200 J combined over 10 s. The crank meter reports 1800 J for one rider. Both meters are exact and refer to the same work convention.",
            "Find the rear rider's mean power, or the tandem mean if only that is determined. Justify.",
            "Can rear rider mean power be isolated?",
            Branch(
                "The individual meter is assigned to the front rider over the tandem interval.",
                "Subtract front work. (4200 - 1800) / 10 = 240 W.",
                Number("rear power", 240, "W", 0.1),
                "Both riders' contributions are identifiable by subtraction.",
            ),
            Branch(
                "The individual meter is assigned to the front rider over the immediately preceding 10 s interval.",
                "The combined mean is 4200 / 10 = 420 W.",
                Number("combined power", 420, "W", 0.1),
                "Work from another interval does not split the tandem total.",
                "one rider's work in the tandem interval",
            ),
        ),
        pair(
            "aggregation-rule",
            7,
            "Lab X records the highest of three valid jumps, 42 cm. Lab Y reports 46 cm from three valid jumps by the same athlete on the same device and protocol apart from aggregation.",
            "Give the signed Y minus X report difference and decide whether it compares best jumps directly.",
            "Is a direct comparison of the best jumps justified?",
            Branch(
                "Y's summary is the arithmetic mean.",
                "46 - 42 = 4 cm in displayed summaries.",
                Number("report difference", 4, "cm", 0.01),
                "The difference mixes a mean and a maximum. The difference between best jumps is at least 4 cm but its exact value is unknown.",
                "Y's maximum or its individual trials",
            ),
            Branch(
                "Y's summary is the sample maximum.",
                "46 - 42 = 4 cm in recorded maxima.",
                Number("report difference", 4, "cm", 0.01),
                "The recordings directly compare the two best jumps. This alone need not demonstrate adaptation.",
            ),
        ),
        pair(
            "load-standardisation",
            7,
            "A bench-press power profile was recorded at 60 kg last month and 66 kg this month, with power 350 W then 370 W. The protocol defines a match by percentage of each month's measured maximum load, not by kilograms.",
            "Compute the signed change in reported power and decide whether it is a matched relative-load comparison.",
            "Do these sessions meet the protocol's relative-load matching rule?",
            Branch(
                "The respective maximum loads were 100 kg and 110 kg.",
                "370 - 350 = 20 W. Both ratios are 0.60.",
                Number("power difference", 20, "W", 0.1),
                "The comparison is matched by the specified relative-load rule.",
            ),
            Branch(
                "The respective maximum loads were 100 kg and 120 kg.",
                "370 - 350 = 20 W. The ratios are 0.60 and 0.55.",
                Number("power difference", 20, "W", 0.1),
                "The relative loads differ. A raw power difference cannot be reported as matched.",
                "power at a common percentage of maximum",
            ),
        ),
        pair(
            "allocation-effect",
            8,
            "A concealed lottery assigned athletes to two equal groups. Only feedback and rest conditions can differ by design. The groups show average improvements of 3.4 cm with feedback and 1.6 cm without. Outcomes were measured identically, there was full adherence and follow-up, and there was no interference.",
            "Calculate the feedback minus no-feedback difference in means and say whether the design supports interpreting it as an estimate of the average causal effect of feedback alone. Explain limits.",
            "Does random assignment here isolate the effect of feedback alone?",
            Branch(
                "The feedback group alone also received extra rest.",
                "3.4 - 1.6 = 1.8 cm.",
                Number("contrast", 1.8, "cm", 0.01),
                "Randomization supports an estimate for the bundle. The effect of feedback alone is not isolated.",
                "a comparison holding rest fixed or a justified way to separate its effect",
            ),
            Branch(
                "Both groups also received the same extra rest.",
                "3.4 - 1.6 = 1.8 cm.",
                Number("contrast", 1.8, "cm", 0.01),
                "At the common rest condition, random assignment supports an estimate of the feedback effect without establishing precision or certainty.",
            ),
        ),
        pair(
            "reporting-population",
            8,
            "In a recovery study, 30 players enrolled and 24 of them provided follow-up measurements. The six others may have improved or worsened. The 24 recorded changes sum to +36 cm.",
            "Compute the observed mean change and decide whether it gives an exact mean for the requested group.",
            "Is the requested group's exact mean change identified?",
            Branch(
                "The requested group is the players providing follow-up.",
                "36 / 24 = 1.5 cm.",
                Number("observed mean", 1.5, "cm", 0.01),
                "The requested mean is identified because all members of that group have recorded changes.",
            ),
            Branch(
                "The requested group is the players originally enrolled.",
                "36 / 24 = 1.5 cm.",
                Number("observed mean", 1.5, "cm", 0.01),
                "The requested mean is unidentified because it includes players with missing changes.",
                "the six missing changes or their sum",
            ),
        ),
        pair(
            "pressure-footprint",
            4,
            "A pressure insole has two equal cells of 10 cm² each. The area-mean pressures read 30 and 50 kPa. Each kPa over a square centimetre contributes 0.1 N. There is no force outside these cells.",
            "What total normal force is indicated and is that an exact true force or only a limit? Explain.",
            "Does the insole determine an exact true total normal force?",
            Branch(
                "The readout caps each cell at 50 kPa and is exact below that.",
                "(30 + 50) × 10 × 0.1 = 80 N indicated.",
                Number("indicated", 80, "N", 0.1),
                "The last cell can be at or above its cap, so 80 N is a lower bound.",
                "the uncapped pressure in the second cell",
            ),
            Branch(
                "The readout caps each cell at 60 kPa and is exact below that.",
                "(30 + 50) × 10 × 0.1 = 80 N indicated.",
                Number("indicated", 80, "N", 0.1),
                "Both cells are below their cap, establishing the exact total.",
            ),
        ),
    )
    return tuple(sorted((d for group in pairs for d in group), key=lambda d: d.case.id))
