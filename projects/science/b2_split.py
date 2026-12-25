"""Prospective RES-1029 split policy: evidence lineage, measured coverage, constrained assignment.

Three dimensions stay separate:

* ``domains`` describe curriculum coverage. A shared domain never joins two publications.
* the lineage register records evidence dependence. HARD and UNRESOLVED edges join publications.
* instruction lineage (variants, counterfactuals, shared problem structure) joins rows.

Dependence signals are recomputed from the exact article bytes. A signal nobody adjudicated fails
closed, so a new citation or shared author cannot pass unnoticed. No signal is proof on its own,
and the absence of one does not prove independence.
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import multiprocessing
import re
import stat
import sys
import unicodedata
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from projects.science import b2_corpus, b2_raw, benchmark

ROLES = ("train", "validation", "screen")
DECISIONS = ("HARD", "UNRESOLVED", "INDEPENDENT")
JOINING = frozenset({"HARD", "UNRESOLVED"})
SALT = "RES-1029-SPLIT-2"
SHARED_REFERENCES = 5
TITLE_RUN = 60
REGISTRY = re.compile(
    r"\b(NCT\d{8}|ACTRN\d{10,}|ISRCTN\d+|ChiCTR\w+|CRD\d{8,}|DRKS\d{8})\b", re.IGNORECASE
)
# A passage counts for a domain only on repeated vocabulary, never on the publication's label.
CUES = {
    domain: re.compile(cue, re.IGNORECASE)
    for domain, cue in {
        "biomechanics": r"kinemat|kinetic|ground reaction|joint angle|stiffness|braking|propulsi"
        r"|stride|cent(?:er|re) of mass|impulse|lower limb|foot[- ]?strike|foot contact",
        "exercise_physiology": r"lactate|oxygen|\bV.?O2|aerobic|glycoly|energy (?:system|supply)"
        r"|heart rate|metabol|phosphocreatine|serum|vitamin|critical power|ventilatory",
        "football_field": r"soccer|football|team sport|yo-?yo|repeated[- ]sprint"
        r"|change of direction|\bCOD\b|match[- ]play|field test|sprint (?:time|perform|test)",
        "measurement": r"reliab|validity|measurement error|coefficient of variation|\bCVs?\b"
        r"|\bICCs?\b|agreement|(?<!risk of )(?<!publication )\bbias"
        r"|test[- ]retest|minimal detectable|standard error of meas",
        # Training-load content has its own topic, so it is never counted here as modelling.
        "modelling_training": r"machine learning|predicti|cross-validation|overfit"
        r"|generali[sz]ation|impulse[- ]response|fitness[- ]fatigue|neural network"
        r"|random forest|algorithm|goodness of fit",
        "neuromuscular": r"neuromuscular|motor unit|muscle activ|electromyogra|\bs?EMG\b"
        r"|voluntary|cross-bridge|fascicle|tendon|muscle fib|activation",
        "signal_processing": r"filter|cut-?off freq|sampling (?:rate|freq)|noise|signal|\bHz\b"
        r"|spectr|onset detection|smoothing|detection|threshold",
        "statistics_methods": r"effect size|confidence interval|p[- ]?value|heterogene"
        r"|sample size|statistical|meta-analy|regression|random[- ]effects|ANOVA|Bayesian",
        "strength_power": r"strength|power output|peak power|force[- ]velocity|countermovement"
        r"|\bCMJ\b|squat|plyometric|jump height|resistance training",
    }.items()
}
DOMAINS = tuple(sorted(CUES))
TOPICS = {
    "training_load_response": re.compile(
        r"training loads?|impulse[- ]response|fitness[- ]fatigue|training impulse|TRIMP"
        r"|dose[- ]response",
        re.IGNORECASE,
    )
}
SUBJECTS = (*DOMAINS, *sorted(TOPICS))
MIN_CUES = 2


def _letters(text: str) -> str:
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", plain.lower())


def _runs(text: str) -> set[str]:
    """Letter runs longer than any journal name, so a match means a shared title."""
    return {text[i : i + TITLE_RUN] for i in range(len(text) - TITLE_RUN + 1)}


def _references(root: ET.Element) -> tuple[list[str], set[str]]:
    """Every normalized reference and its runs. Many articles carry no structured title."""
    texts = [_letters("".join(ref.itertext())) for ref in root.iter("ref")]
    return texts, {run for text in texts for run in _runs(text)}


def _overlap(texts: Sequence[str], other: set[str]) -> int:
    return sum(not _runs(text).isdisjoint(other) for text in texts)


def _author(name: str) -> str:
    # "Jiménez-Reyes" and "Jiménez Reyes" are one author.
    parts = re.split(r"[\s\u2010\u2011-]+", name.strip())
    return _letters(parts[0][:1] + parts[-1]) if parts else ""


def signals(
    sources: Mapping[str, Mapping[str, Any]], articles: Mapping[str, bytes]
) -> dict[tuple[str, str], list[str]]:
    """Mechanical reasons to examine a pair, from exact bytes. Topic tags are not consulted."""
    if set(sources) != set(articles):
        raise b2_corpus.CorpusError("lineage signals need every source's exact bytes")
    texts, keys, registry, people = {}, {}, {}, {}
    for pmcid, raw in articles.items():
        if b2_corpus.sha256(raw) != sources[pmcid]["xml_sha256"]:
            raise b2_corpus.CorpusError(f"{pmcid}: stored bytes differ from manifest")
        root = ET.fromstring(raw.lstrip())
        texts[pmcid], keys[pmcid] = _references(root)
        for back in root.iter("ref-list"):
            back.clear()
        registry[pmcid] = {m.upper() for m in REGISTRY.findall("".join(root.itertext()))}
        people[pmcid] = {_author(a) for a in sources[pmcid]["authors"]} - {""}
    found: dict[tuple[str, str], list[str]] = {}
    for a, b in itertools.combinations(sorted(sources), 2):
        reasons = []
        for left, right in ((a, b), (b, a)):
            title = _letters(sources[right]["title"])[:60]
            doi = _letters(str(sources[right]["doi"] or ""))
            if any((title in t) or (doi and doi in t) for t in texts[left]):
                reasons.append(f"cites:{left}>{right}")
        if shared := sorted(people[a] & people[b]):
            reasons.append("shared_author:" + ",".join(shared))
        if shared := sorted(registry[a] & registry[b]):
            reasons.append("shared_registration:" + ",".join(shared))
        common = min(_overlap(texts[a], keys[b]), _overlap(texts[b], keys[a]))
        if common >= SHARED_REFERENCES:
            reasons.append(f"shared_references:{common}")
        if reasons:
            found[(a, b)] = reasons
    return found


def check_register(
    register: Mapping[str, Any],
    sources: Iterable[str],
    found: Mapping[tuple[str, str], Sequence[str]] | None = None,
) -> list[tuple[str, str]]:
    """Joining edges of a complete register. Unadjudicated or altered signals fail closed."""
    known = set(sources)
    if register.get("schema") != "RES1029-LINEAGE-2":
        raise b2_corpus.CorpusError("unknown lineage register")
    if set(register["provenance"]) != known or any(
        not str(note).strip() for note in register["provenance"].values()
    ):
        raise b2_corpus.CorpusError("every source needs a study-provenance record")
    seen: dict[tuple[str, str], Mapping[str, Any]] = {}
    for edge in register["edges"]:
        pair = (edge["a"], edge["b"])
        if pair[0] >= pair[1] or not set(pair) <= known or pair in seen:
            raise b2_corpus.CorpusError(f"invalid lineage edge {pair}")
        if edge["decision"] not in DECISIONS or not edge["basis"].strip():
            raise b2_corpus.CorpusError(f"unadjudicated lineage edge {pair}")
        seen[pair] = edge
    if found is not None:
        recorded = {p: list(e["signals"]) for p, e in seen.items() if e["signals"]}
        if recorded != {p: list(r) for p, r in found.items()}:
            raise b2_corpus.CorpusError("lineage register differs from the recomputed signals")
    return sorted(p for p, e in seen.items() if e["decision"] in JOINING)


def groups(sources: Iterable[str], edges: Iterable[tuple[str, str]]) -> dict[str, list[str]]:
    """Connected components of the joining edges, keyed by a digest of their members."""
    parent = {pmcid: pmcid for pmcid in sources}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for a, b in edges:
        parent[find(a)] = find(b)
    members: dict[str, list[str]] = collections.defaultdict(list)
    for pmcid in sorted(parent):
        members[find(pmcid)].append(pmcid)
    return {
        b2_corpus.sha256((f"{SALT}|" + "\n".join(found)).encode()): found
        for found in sorted(members.values())
    }


def subjects(text: str) -> list[str]:
    """Domains and topics a passage actually discusses."""
    return [s for s in SUBJECTS if len((CUES | TOPICS)[s].findall(text)) >= MIN_CUES]


def measure(
    rows: Iterable[Mapping[str, Any]], declared: Mapping[str, Sequence[str]]
) -> dict[str, dict[str, int]]:
    """Retained tokens per source and subject, where the reviewed declaration also names it."""
    totals: dict[str, dict[str, int]] = {pmcid: {} for pmcid in declared}
    for row in rows:
        for subject in subjects(row["text"]):
            if subject in declared[row["source"]]:
                mine = totals[row["source"]]
                mine[subject] = mine.get(subject, 0) + row["tokens"]
    return totals


def supply(
    members: Mapping[str, Sequence[str]], measured: Mapping[str, Mapping[str, int]]
) -> dict[str, dict[str, int]]:
    out = {}
    for group, sources in members.items():
        total: collections.Counter[str] = collections.Counter()
        for pmcid in sources:
            total.update(measured[pmcid])
        out[group] = dict(total)
    return out


def shortfalls(
    chosen: Iterable[str], held: Mapping[str, Mapping[str, int]], need: Mapping[str, Any]
) -> list[str]:
    """Subjects without enough independent groups that each carry the minimum content."""
    chosen = list(chosen)
    return [
        subject
        for subject in SUBJECTS
        if sum(held[g].get(subject, 0) >= need["group_tokens"] for g in chosen)
        < need["priority_groups" if subject in need["priority"] else "groups"]
    ]


def solve(
    members: Mapping[str, Sequence[str]],
    measured: Mapping[str, Mapping[str, int]],
    sizes: Mapping[str, int],
    policy: Mapping[str, Any],
) -> dict[str, str]:
    """Assign whole groups to roles; the feasible draw that holds out the fewest tokens wins.

    Each draw walks the groups in a salted-hash order and gives a held-out role only groups that
    fill one of its shortfalls. Nothing depends on model output, and ties break on the draw number.
    """
    held = supply(members, measured)
    weight = {g: sum(sizes[p] for p in members[g]) for g in members}
    best: tuple[int, int, dict[str, str]] | None = None
    for draw in range(policy["draws"]):
        order = sorted(members, key=lambda g: b2_corpus.sha256(f"{SALT}|{draw}|{g}".encode()))
        role = dict.fromkeys(members, "train")
        for target in ("validation", "screen"):
            need = policy[target]
            for group in order:
                if role[group] != "train":
                    continue
                now = [g for g in order if role[g] == target]
                missing = shortfalls(now, held, need)
                if not missing:
                    break
                if any(held[group].get(s, 0) >= need["group_tokens"] for s in missing):
                    role[group] = target
        if any(
            shortfalls([g for g in order if role[g] == r], held, policy[r]) for r in policy["roles"]
        ):
            continue
        cost = sum(weight[g] for g in order if role[g] != "train")
        if best is None or (cost, draw) < best[:2]:
            best = (cost, draw, role)
    if best is None:
        raise b2_corpus.CorpusError("no feasible split under the frozen policy")
    return best[2]


def check_assignment(
    roles: Mapping[str, str],
    members: Mapping[str, Sequence[str]],
    measured: Mapping[str, Mapping[str, int]],
    policy: Mapping[str, Any],
) -> None:
    """Every source has one role, no dependent group is divided, and each role is covered."""
    if set(roles) != {p for found in members.values() for p in found}:
        raise b2_corpus.CorpusError("assignments must cover exactly the eligible sources")
    if not set(roles.values()) <= set(ROLES):
        raise b2_corpus.CorpusError("unknown split role")
    for found in members.values():
        if len({roles[p] for p in found}) != 1:
            raise b2_corpus.CorpusError(f"dependent sources cross roles: {found}")
    held = supply(members, measured)
    for role in policy["roles"]:
        chosen = [g for g, found in members.items() if roles[found[0]] == role]
        if missing := shortfalls(chosen, held, policy[role]):
            raise b2_corpus.CorpusError(f"{role} lacks coverage: {missing}")


def check_instruction_lineage(rows: Sequence[Mapping[str, Any]], roles: Mapping[str, str]) -> None:
    """Rows inherit their source's role; variants of one problem can never cross roles."""
    lineage: dict[str, str] = {}
    for row in rows:
        role = roles.get(row["source"])
        if role is None or not row.get("lineage"):
            raise b2_corpus.CorpusError(f"{row['id']}: unknown source or instruction lineage")
        for key in row["lineage"]:
            if lineage.setdefault(key, role) != role:
                raise b2_corpus.CorpusError(f"{row['id']}: instruction lineage {key} crosses roles")
    question = [(r, b2_corpus.Prepared(r["messages"][0]["content"])) for r in rows]
    for (a, left), (b, right) in itertools.combinations(question, 2):
        if roles[a["source"]] != roles[b["source"]] and (
            b2_corpus.jaccard(left.text, right.text) >= b2_corpus.DUPLICATE_JACCARD
        ):
            raise b2_corpus.CorpusError(f"{a['id']} and {b['id']}: near-duplicates cross roles")


# ---------------------------------------------------------------- frozen design


class Precomputed:
    """The unchanged exclusion screen, evaluated once per passage across processes."""

    def __init__(self, screen: Any, texts: Iterable[str], workers: int) -> None:
        global _SCREEN
        self.metadata = screen.metadata
        unique = sorted(set(texts))
        _SCREEN = screen
        try:
            context = multiprocessing.get_context("fork")
            with context.Pool(workers) as pool:
                found = pool.map(_match, unique, chunksize=16)
        finally:
            _SCREEN = None
        self._found = dict(zip(unique, found, strict=True))

    def matches(self, text: str) -> list[dict[str, str]]:
        return self._found[text]


_SCREEN: Any = None


def _match(text: str) -> list[dict[str, str]]:
    result: list[dict[str, str]] = _SCREEN.matches(text)
    return result


def combined(design: Mapping[str, Any], base: Mapping[str, Any]) -> dict[str, Any]:
    """The unchanged 37-source manifest plus the reviewed additions."""
    if design.get("schema") != "RES1029-SPLIT-INPUTS-2":
        raise b2_corpus.CorpusError("unknown split design")
    b2_raw.validate_manifest(dict(base))
    known = {e["pmcid"] for e in (*base["eligible_sources"], *base["excluded_sources"])}
    added = [e["pmcid"] for e in design["additions"]]
    if len(set(added)) != len(added) or known & set(added):
        raise b2_corpus.CorpusError("additions repeat an inventoried source")
    withdrawn = design["withdrawn"]
    if not set(withdrawn) <= known or any(not why.strip() for why in withdrawn.values()):
        raise b2_corpus.CorpusError("a withdrawal needs a known source and a reason")
    eligible = [
        e for e in (*base["eligible_sources"], *design["additions"]) if e["pmcid"] not in withdrawn
    ]
    if set(design["domains"]) != {e["pmcid"] for e in eligible} or any(
        not found or not set(found) <= set(SUBJECTS) for found in design["domains"].values()
    ):
        raise b2_corpus.CorpusError("every source needs reviewed domains from the taxonomy")
    return {**base, "eligible_sources": eligible, "eligible_count": len(eligible)}


def freeze(
    design: Mapping[str, Any],
    register: Mapping[str, Any],
    base: Mapping[str, Any],
    store: Path,
    tokenizer: Path,
    screen: Any,
    workers: int = 4,
) -> tuple[dict[str, bytes], dict[str, Any], dict[str, Any]]:
    """Derive lineage groups, measured supply and roles, then build the raw files under them."""
    manifest = combined(design, base)
    sources = {e["pmcid"]: e for e in manifest["eligible_sources"]}
    bank = benchmark.load()
    b2_corpus.check_bank_citations(sources, bank.sources)
    if any(sources[p]["bank_cited"] for p in sources):
        raise b2_corpus.CorpusError("a bank-cited source cannot enter any role")
    articles = {p: (store / f"{p}.xml").read_bytes() for p in sources}
    members = groups(sources, check_register(register, sources, signals(sources, articles)))
    group_for = {p: g for g, found in members.items() for p in found}
    ready = Precomputed(
        screen, (t for p, raw in articles.items() for _, _, t in b2_raw.passages(raw, p)), workers
    )

    def build(roles: dict[str, str]) -> tuple[dict[str, bytes], dict[str, Any]]:
        lineage = {"assignments": roles, "components": members, "limitation": design["limitation"]}
        return b2_raw.build(
            {**manifest, "split_lineage": lineage},
            store,
            tokenizer,
            screen=ready,
            assignment=(roles, group_for),
        )

    # Measure on an undivided build, so no provisional role can influence the supply.
    pooled, _ = build(dict.fromkeys(sources, "train"))
    rows = [json.loads(line) for line in pooled["raw-train.jsonl"].splitlines()]
    measured = measure(rows, design["domains"])
    sizes: collections.Counter[str] = collections.Counter()
    for row in rows:
        sizes[row["source"]] += row["tokens"]
    by_group = solve(members, measured, sizes, design["policy"])
    roles = {p: by_group[group_for[p]] for p in sorted(sources)}
    check_assignment(roles, members, measured, design["policy"])
    files, report = build(roles)
    held = supply(members, measured)
    split = {
        "schema": "RES1029-SPLIT-2",
        "status": "PREPARATION_ONLY; grants no training admission",
        "inputs_sha256": b2_corpus.sha256(b2_corpus.canonical(design)),
        "lineage_sha256": b2_corpus.sha256(b2_corpus.canonical(register)),
        "base_manifest_sha256": b2_corpus.sha256(b2_corpus.canonical(base)),
        "roles": roles,
        "groups": members,
        "measured_tokens": measured,
        "coverage": {
            role: {
                subject: {
                    "tokens": sum(measured[p].get(subject, 0) for p in roles if roles[p] == role),
                    "groups": sum(
                        by_group[g] == role
                        and held[g].get(subject, 0) >= design["policy"][role]["group_tokens"]
                        for g in members
                    ),
                }
                for subject in SUBJECTS
            }
            for role in ROLES
        },
        "totals": {
            role: {
                "publications": sum(r == role for r in roles.values()),
                "groups": sum(r == role for r in by_group.values()),
                "passages": report["counts"][role],
                "tokens": report["tokens_by_split"][role],
            }
            for role in ROLES
        },
        "structural_transfer": design["structural_transfer"],
        "screen": screen.metadata,
        "files": report["files"],
    }
    return files, report, split


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("store", "tokenizer", "b1-evidence-root", "b2-evidence-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="require the committed split")
    parser.add_argument("--version", type=int, choices=(2, 3), default=3)
    args = parser.parse_args(argv)
    from dynamislm.training_data.processing import require_external
    from projects.science.b2_recovery_screen import load_exclusions

    out = require_external(args.output)
    data = b2_corpus.DATA
    design, register, base = (
        json.loads((data / name).read_bytes())
        for name in (
            "split-v2-inputs.json",
            f"lineage-v{args.version}.json",
            "recovery-sources.json",
        )
    )
    screen = load_exclusions(args.b1_evidence_root, args.b2_evidence_root)
    files, report, split = freeze(design, register, base, args.store, args.tokenizer, screen)
    text = json.dumps(split, indent=2, sort_keys=True) + "\n"
    if args.check and text != (data / f"split-v{args.version}.json").read_text():
        raise b2_corpus.CorpusError("the committed split is not reproducible")
    files[f"split-v{args.version}.json"] = text.encode()
    files["report.json"] = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    out.mkdir(mode=stat.S_IRWXU, exist_ok=False)
    for name, content in files.items():
        (out / name).write_bytes(content)
        (out / name).chmod(stat.S_IRUSR | stat.S_IWUSR)
    print(json.dumps({"totals": split["totals"], "coverage": split["coverage"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
