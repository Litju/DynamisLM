"""Prospective L3 builders and L4 checks. No release or training admission."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from statistics import mean

from projects.football import integrated_audit, recovery, recovery_tools
from projects.football.corpus import TASKS, Row, lesson
from projects.football.integrated_study import RELEASE
from projects.harness.ledger import canonical, sha256
from projects.harness.stats import cluster_bootstrap


def parent(root: Path) -> Iterator[Row]:
    """Keep pinned L0-L2 ancestry and eligible L3 rows. Replace the concentrated blocks."""
    integrated_audit.verify(root, RELEASE)
    templates = set()
    for line in (root / "L3.jsonl").read_bytes().splitlines():
        r = json.loads(line)
        if r["domain"] == "longitudinal":
            continue
        if r["role"] == "train":
            if r["domain"] == "decision" or r["lineage"] in {
                "packing",
                "order",
                "logic",
                "budget",
                "chance",
                "clock",
                "inverse",
            }:
                continue
            key = masked(r["messages"][-1]["content"])
            if key in templates and r["origin"] == "biosyngen":
                continue
            templates.add(key)
        yield r


def masked(text: str) -> str:
    return re.sub(r"[+-]?\d+(?:\.\d+)?", "#", " ".join(text.split()))


def changes(items: list[Row], role: str) -> Iterator[Row]:
    recovery.audit(items)
    for i in items:
        valid = bool(i["gold"]["endpoint"])
        mode = ("direct", "malformed", "hybrid")[len(i["codes"]) % 3]
        if not valid and len(i["codes"]) == 6:
            mode = "denied"
        for view in ("native", mode):
            yield dict(
                recovery_tools.lesson(i, view),
                role=role,
                lineage="protocol-" + i["family"],
                family=i["family"],
                domain="longitudinal",
                objective="reasoning" if view == "native" else "tools",
                origin="synthetic",
                case=i,
                mode=view,
            )


def general() -> Iterator[Row]:
    for kind, q, a in [
        (
            "quantifiers",
            "Give the logical negation of 'Every parcel arrived on time'.",
            "At least one parcel did not arrive on time. One counterexample defeats "
            "the universal claim.",
        ),
        (
            "recursion",
            "Why does recursively removing the first letter eventually stop?",
            "For a finite word each call shortens the word by one. Stop on the "
            "empty word before removing another letter.",
        ),
        (
            "fractions",
            "A baker uses a quarter of a bag, then half the remainder. What fraction remains?",
            "Three quarters remain after the first use. Keeping half of that leaves "
            "three eighths of the original bag.",
        ),
        (
            "precedence",
            "Can A precede B, B precede C and C precede A in a strict order?",
            "No. Transitivity puts A before C. Putting C before A would put A before itself.",
        ),
        (
            "sampling",
            "Every respondent liked the service. Does that establish every customer liked it?",
            "No. Customers who did not respond could have a different opinion. The "
            "claim covers respondents only.",
        ),
        (
            "stable-sort",
            "Sort pine, fir, oak by length, preserving ties.",
            "fir, oak, pine. Fir and oak both have three letters, so their original "
            "order is preserved.",
        ),
        (
            "condition",
            "A pass is required to enter. Does holding a pass guarantee entry?",
            "No. A necessary condition need not suffice. For example, the building "
            "might be closed.",
        ),
        (
            "rate",
            "A tap fills a third of a tank per hour and a drain removes a sixth. Time from empty?",
            "At constant rates the net gain is one sixth of a tank per hour. One "
            "tank therefore takes six hours.",
        ),
        (
            "editing",
            "Rewrite 'Although it rained, we played' using 'despite'.",
            "Despite the rain, we played.",
        ),
        (
            "data",
            "Give JSON for a Boolean enabled flag that is false and an empty list of tags.",
            json.dumps(dict(enabled=False, tags=[])),
        ),
    ]:
        yield lesson(
            "train", "general-" + kind, "retention", kind, "synthetic", q, a, objective="retention"
        )


# Each pair tests one capability twice. Both arms receive both phrasings at the same seed.
PROBES = [
    (
        "negation",
        True,
        "Is 'none' compatible with 'at least one'?",
        "Can zero items satisfy at least one?",
        "no",
    ),
    (
        "constraint",
        True,
        "Reply with just the lowercase word tide.",
        "Write only tide in lowercase.",
        "tide",
    ),
    (
        "missing",
        True,
        "Which JSON literal denotes missing data?",
        "Return JSON's null literal.",
        "null",
    ),
    (
        "access",
        True,
        "Does read-only permission allow editing?",
        "Can a read-only user write?",
        "no",
    ),
    ("arithmetic", False, "What is nine squared?", "Multiply nine by itself.", "81"),
    ("date", False, "Which month precedes May?", "Name the month immediately before May.", "April"),
    ("spelling", False, "Reverse the letters in elm.", "Write elm backwards.", "mle"),
    ("grammar", False, "Plural of mouse?", "Give the plural noun for mouse.", "mice"),
    (
        "sequence",
        False,
        "Next even integer after 18?",
        "Smallest even integer greater than 18?",
        "20",
    ),
    ("code", False, "Python type of ().", "Name the type of an empty Python tuple.", "tuple"),
]


def retention(
    before: dict[str, tuple[bool, bool]], after: dict[str, tuple[bool, bool]], severe: set[str]
) -> Row:
    ids = {p[0] for p in PROBES}
    if (
        set(before) != ids
        or set(after) != ids
        or severe - ids
        or any(
            len(v) != 2 or any(type(b) is not bool for b in v)
            for v in [*before.values(), *after.values()]
        )
    ):
        raise ValueError("incomplete retention pairs")
    lost = [k for k in ids if all(before[k]) and not any(after[k])]
    critical = [k for k, c, *_ in PROBES if c and k in lost]
    estimate = cluster_bootstrap(
        {k: [mean(after[k]) - mean(before[k])] for k in ids}, mean, draws=10000, seed=1088
    )
    return dict(
        paired=estimate,
        confirmed=sorted(lost),
        critical=critical,
        severe=sorted(severe),
        noninferior=not severe
        and not critical
        and estimate["low"] is not None
        and estimate["low"] >= -0.05,
    )


def preflight(rows: list[Row]) -> Row:
    """Check actual rendered prompts, source and structure splits before any export."""
    roles: dict[str, set[str]] = defaultdict(set)
    seen = set()
    cases: dict[str, list[Row]] = defaultdict(list)
    templates: Counter[str] = Counter()
    for r in rows:
        prompt = r["messages"][0]["content"]
        key = sha256(canonical(r["messages"]))
        if key in seen:
            raise ValueError("duplicate conversation")
        seen.add(key)
        for lineage in (r["lineage"], r.get("source", r["lineage"]), masked(prompt)):
            roles[str(lineage)].add(r["role"])
        if r["domain"] == "longitudinal":
            case = r["case"]
            expected = recovery_tools.lesson(case, r["mode"])
            if any(r[k] != v for k, v in expected.items()):
                raise ValueError("rendered trajectory drift")
            view = "native" if r["mode"] == "native" else "tools"
            roles["protocol-" + case["family"]].add(r["role"])
            cases[r["role"] + "/" + view].append(case)
        templates[masked(r["messages"][-1]["content"])] += 1
    if not cases or any(len(v) > 1 for v in roles.values()):
        raise ValueError("missing comparisons or split leakage")
    return dict(
        version="RES-1088-L3-preview",
        comparisons={k: recovery.audit(v) for k, v in cases.items()},
        templates=len(templates),
        concentration=sorted(templates.values(), reverse=True),
        lineages=len({r["lineage"] for r in rows}),
        digest=sha256(canonical(rows)),
    )


def reproduce(root: Path) -> Row:
    """Read only the pinned private development archive. Do not grade historical replies."""
    integrated_audit.verify(
        root, "1acfa0e769fbbcfee77029ff2fb30a0c77ea12a025e8ede8d4056b817829df9a"
    )

    def read(name: str) -> list[Row]:
        return list(map(json.loads, (root / "corpus" / name).read_bytes().splitlines()))

    rows = read("train.jsonl")
    groups: dict[str, list[Row]] = defaultdict(list)
    counts: Counter[str] = Counter()
    for row, m in zip(rows, read("train.metadata.jsonl"), strict=True):
        messages = row["messages"]
        if m["task_type"] in ("packing", "order", "chance", "inverse", "logic", "clock", "budget"):
            groups["bulk"].append(row)
        if m["task_type"] == "biosyngen":
            groups["propulsion"].append(row)
        if "pair" in m:
            names = sum(n in messages[0]["content"] for n in TASKS[m["family"]][1:3])
            counts[f"{names}/{m['decision']}"] += 1
            for turn in messages:
                if turn["role"] == "tool":
                    counts[json.loads(turn["content"])["outcome"]] += 1
    arms = {}
    for arm in ("base", "mid", "final"):
        folder = root / "evidence/continuation" / arm
        outcomes = json.loads((folder / "outcomes.json").read_bytes())["outcomes"]
        native = [v for k, v in outcomes.items() if k.startswith("native/")]
        arms[arm] = dict(
            native=len(native),
            refusal_phrase=sum("no valid change" in v["reply"].lower() for v in native),
            tools=Counter(
                f"{v['receipt']['outcome']}/{v['stop']}"
                for k, v in outcomes.items()
                if k.startswith("combined/")
            ),
            steps_per_second=json.loads((folder / "contract.json").read_bytes())[
                "steps_per_second"
            ],
        )
    return dict(
        archive_entries=len((root / "SHA256SUMS").read_bytes().splitlines()),
        all_rows=recovery.diversity(rows),
        groups={k: recovery.diversity(v) for k, v in groups.items()},
        counts=counts,
        arms=arms,
    )
