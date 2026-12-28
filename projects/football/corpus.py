"""RES-1085 private, pre-admission Science-Reason-Action corpus."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
from collections import Counter
from collections.abc import Iterator
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from typing import Any

from scripts.a03_scientific_admission import submit_scientific_action_v3

from dynamislm import AthleteIdentity, InstanceIdentifier, build_longitudinal_record
from dynamislm.external_load.metrics import calculate_relative_distance
from dynamislm.external_load.registry import METER, MINUTE
from dynamislm.football.models import MatchSession
from dynamislm.longitudinal.models import LongitudinalRecordOrigin
from projects.action.contracts import a02_v3_contract as v3
from projects.football import cases, world
from projects.football.corpus_sources import GYM, WHITE, measured, mechanics, papers
from projects.football.inventory import TWELVE_TEST_FAMILIES
from projects.harness.ledger import canonical, publish, sha256
from projects.harness.runner import outside_repositories
from projects.science import b2_corpus, student_worker, teacher_rows
from projects.science import fact_corpus as fc
from projects.science import fact_records as fr

Row = dict[str, Any]
# Constructed examples, never population bounds. Each alternate changes the protocol or method.
TASKS = {
    "cmj": ("CMJ height", "force plate impulse-momentum", "optical mat flight time", METER, 0.33),
    "dj": ("drop jump contact duration", "20 cm drop", "40 cm drop", world.SECOND, 0.23),
    "imtp": (
        "IMTP peak vertical force",
        "gross force",
        "net force after baseline removal",
        world.NEWTON,
        2600.0,
    ),
    "squat_vbt": (
        "squat mean concentric speed",
        "fixed load to parallel",
        "same load to half depth",
        world.METERS_PER_SECOND,
        0.68,
    ),
    "bench_vbt": (
        "bench press mean concentric speed",
        "fixed load with two-second pause",
        "touch and go",
        world.METERS_PER_SECOND,
        0.57,
    ),
    "bench_press_throw": (
        "bench throw sampled peak speed",
        "cable encoder",
        "camera tracking",
        world.METERS_PER_SECOND,
        1.49,
    ),
    "medicine_ball_throw": (
        "medicine ball throw distance",
        "seated with back support",
        "standing with step",
        METER,
        5.5,
    ),
    "short_linear_sprint": (
        "10 m split time",
        "standing start",
        "rolling start",
        world.SECOND,
        1.87,
    ),
    "max_sprint_velocity": (
        "sampled peak sprint speed",
        "radar",
        "optical tracker",
        world.METERS_PER_SECOND,
        8.8,
    ),
    "cod_505": ("505 time", "left turn", "right turn", world.SECOND, 2.41),
    "ift_30_15": (
        "30-15 final completed stage speed",
        "standard course",
        "modified course",
        world.KM_PER_HOUR,
        18.0,
    ),
    "rsa": (
        "repeated sprint best time",
        "six 30 m efforts",
        "six 20 m efforts",
        world.SECOND,
        4.32,
    ),
}


def lesson(
    role: str, lineage: str, domain: str, family: str, origin: str, q: str, a: str, **extra: Any
) -> Row:
    return dict(
        role=role,
        lineage=lineage,
        domain=domain,
        family=family,
        origin=origin,
        messages=[dict(role="user", content=q), dict(role="assistant", content=a)],
        **extra,
    )


def twin(
    w: world.FootballWorld,
    family: str,
    index: int,
    x: float,
    y: float,
    change: bool,
    capture: Row | None = None,
) -> Row:
    metric, method, alt, unit, _ = TASKS[family]
    name = f"series-{family.replace('_', '-')}-{index}"
    athlete = AthleteIdentity(InstanceIdentifier("athlete", name))
    sessions = [w.sessions[k] for k in ("test_w1_md2", "test_w2_md2")]
    u = unit.display_label
    if index // 2 % 2:
        method, alt = alt, method
    methods = (method, method if change else alt)
    lead = (
        f"Two weekly tests recorded {metric} at matched points in the match cycle.",
        f"Our monitoring log contains two {metric} readings a week apart.",
        f"Check this week's {metric} against last week's result.",
        f"Can these two weekly {metric} entries support a longitudinal report?",
    )[index % 4]
    q = (
        f"Synthetic player {name}. {lead} "
        f"First {x:g} {u} ({method}), then {y:g} {u} ({methods[1]}). Other settings are fixed. "
        "No method bridge or error bound is supplied. What signed change can I "
        "report, and what remains uncertain?"
    )
    entries = []
    for j, (s, v) in enumerate(zip(sessions, (x, y), strict=True)):
        match = w.sessions[f"match_{j + 1}"]
        if not isinstance(match, MatchSession):
            raise ValueError("missing fixture")
        protocol = family.replace("_", "-") + "-" + sha256(methods[j].encode())[:8]
        entries.append(
            world.make_entry(
                key=f"{name}-{j}-{protocol}",
                athlete=athlete,
                team=w.team,
                season=w.season,
                season_ctx=w.season_context,
                session=s,
                target_match=match,
                metric_key=family.replace("_", "-"),
                test_family_key=family.replace("_", "-"),
                protocol_key=protocol,
                device_key=protocol
                if family in ("cmj", "bench_press_throw", "max_sprint_velocity")
                else "fixed-device",
                estimator_key=protocol if family in ("cmj", "imtp") else "fixed-estimator",
                value=v,
                unit=unit,
                observed_at=s.start_at,
                binding=w.canonical_binding,
            )
        )
    targets = tuple(entries)
    if capture is not None and index % 2 == 0 and index % 6:
        other = "medicine_ball_throw" if family != "medicine_ball_throw" else "short_linear_sprint"
        distractor = w.sessions["test_w1_md4" if index % 6 == 2 else "test_w2_mdp2"]
        entries.append(
            world.make_entry(
                key=name + "-extra",
                athlete=athlete,
                team=w.team,
                season=w.season,
                season_ctx=w.season_context,
                session=distractor,
                target_match=None,
                metric_key=other.replace("_", "-"),
                test_family_key=other.replace("_", "-"),
                protocol_key="other-test",
                device_key="other-instrument",
                estimator_key="other-method",
                value=TASKS[other][4],
                unit=TASKS[other][3],
                observed_at=distractor.start_at,
                binding=w.canonical_binding,
            )
        )
    record = build_longitudinal_record(
        athlete=athlete, entries=entries, origin=LongitudinalRecordOrigin.SYNTHETIC_DETERMINISTIC
    )
    bound = cases._bound(q, entries, (record,))
    operands = [f"observation-{i}" for i, e in enumerate(bound.entries, 1) if e in targets]
    call = cases._v3_change_action(operands)
    attempt = submit_scientific_action_v3(bound, v3.format_action(call))
    if change:
        if (
            not attempt.operation_executed
            or attempt.result is None
            or attempt.outcome != "GROUNDED_RESULT"
        ):
            raise ValueError((name, attempt.reason_codes))
        est = attempt.result.estimates[0]
        delta = round(float(est.value), 4)
        if Decimal(str(delta)) != Decimal(str(y)) - Decimal(str(x)) or est.unit.display_label != u:
            raise ValueError("independent change or unit mismatch")
        result = f"{delta:+g} {u}"
        answer = (
            f"Report a signed change of {result} in {metric}. Both sessions used {method}, "
            f"so the later reading ({y:g} {u}) can be compared with the baseline ({x:g} {u}). "
            "That describes these two tests. Without repeatability evidence I cannot tell whether "
            "the difference exceeds measurement error. It does not identify a training effect."
        )
        action = call
    else:
        if attempt.operation_executed or attempt.outcome != "REFUSED":
            raise ValueError("unbridged dispatch")
        action = cases._v3_none_action()
        abstention = submit_scientific_action_v3(bound, v3.format_action(action))
        if abstention.outcome != "ABSTAINED":
            raise ValueError("abstention failed")
        result = None
        answer = (
            f"Keep the two {metric} observations separate. The first was {x:g} {u} under {method}. "
            f"The second was {y:g} {u} under {alt}. The shared unit does not resolve "
            "the method or protocol difference. "
            "I would withhold a change estimate until the original procedure is "
            "repeated or a validated bridge is available."
        )
    if capture is not None:
        from projects.football.worker import _format_claim_authority, _format_result

        actual = attempt if change else abstention
        capture[name + "-" + ("change" if change else "abstain")] = dict(
            seed=f"1085-{family}-{index}",
            observations=v3.visible_request(bound.model_request())["observations"],
            methods=methods,
            operands=operands,
            action=action,
            request=v3.visible_request(bound.model_request()),
            receipt=dict(
                outcome=actual.outcome,
                execution_authorized=actual.execution_authorized,
                operation_executed=actual.operation_executed,
                result=_format_result(actual),
                claim_authority=_format_claim_authority(actual),
                reason_codes=list(actual.reason_codes),
            ),
        )
    item = lesson(
        "train",
        "weekly-v3",
        "longitudinal",
        family,
        "synthetic",
        q,
        answer,
        pair=name,
        endpoint=result,
        decision="change" if change else "abstain",
        reasons=list(attempt.reason_codes),
        operation=call["operation"],
    )
    if index % 2 == 0:
        item["messages"] = [
            {
                "role": "user",
                "content": "Submit one tool call or an explicit no-action request.\n"
                + canonical(v3.visible_request(bound.model_request())).decode(),
            },
            {"role": "assistant", "content": v3.format_action(action)},
            {
                "role": "user",
                "content": (
                    "Authorized numerical change " + result if result else "No action taken."
                )
                + " Give the practitioner answer.",
            },
            {"role": "assistant", "content": answer},
        ]
        item["action"] = True
    return item


def comparisons(anchors: Row, capture: Row | None = None) -> Iterator[Row]:
    w = world.build_world()
    if set(TASKS) != dict(TWELVE_TEST_FAMILIES).keys():
        raise ValueError("incomplete family coverage")
    for family, (_, _, _, _, base) in TASKS.items():
        for i in range(24 if family in ("cmj", "imtp", "bench_vbt", "squat_vbt") else 10):
            rng = random.Random(f"1085-{family}-{i}")
            x = round(base * rng.uniform(0.85, 1.15), 3)
            y = round(x * (1 + rng.choice((-1, 1)) * rng.uniform(0.02, 0.09)), 3)
            if family == "ift_30_15":
                x = 16.0 + i * 0.5
                y = x + (0.5 if i % 2 else -0.5)
            if family == "imtp":
                mean, sd = map(float, anchors["PMC7824153-3"]["cells"][1].split(" ± "))
                x = float(round(mean + rng.uniform(-0.75, 0.75) * sd))
                y = x + float(rng.randint(-210, 210))
            for change in (True, False):
                r = twin(w, family, i, x, y, change, capture)
                if family == "imtp":
                    r["anchor"] = "PMC7824153-3"
                if r.get("action"):
                    user, action, receipt, final = r["messages"]
                    yield dict(r, messages=[user, action], view="action")
                    question = json.loads(user["content"].split("\n", 1)[1])["question"]
                    r = dict(
                        r,
                        messages=[
                            dict(role="user", content=question + "\n" + receipt["content"]),
                            final,
                        ],
                        view="synthesis",
                        action=False,
                    )
                yield r


def science(evidence: Path, manifest: Row) -> Iterator[Row]:
    split = fc.load_split()
    fc._enter(evidence, split)
    src = fc.load_sources(evidence)
    records = fc.supply(evidence, 4)
    fr.check_lineage_isolation(records)
    manifest["screen"] = fc._SCREEN.metadata
    manifest["sources"] = {}
    rejected = manifest["fact_rejections"] = {}
    for record in [*records, *fc.engine_records()]:
        role = record.split_role
        if role not in ("train", "validation"):
            continue
        source = record.source_id
        spec = fr.build_instruction_specs(record)[0]
        xml = None
        if source in src:
            if fc.unsuitable(record) or not record.empirical_findings:
                continue
            quote = record.empirical_findings[0].verbatim_quote.strip()
            if (
                len(quote.split()) < 12
                or re.search(r"(?i)\b(et al|fig|vs|e\.g|i\.e)$", quote)
                or quote.count("(") != quote.count(")")
                or quote.count("[") != quote.count("]")
                or (
                    quote + "." not in record.source_passage and not quote.endswith((".", "!", "?"))
                )
            ):
                rejected[record.record_id] = ["incomplete quotation"]
                continue
            entry, xml = src[source]
            manifest["sources"][source] = {
                k: entry.get(k)
                for k in (
                    "authors",
                    "title",
                    "doi",
                    "license_uri",
                    "inferred_license_uri",
                    "xml_sha256",
                    "rights_gate",
                )
            }
            answer = (
                f"The relevant statement in the passage is “{quote}” "
                "Keep its interpretation within the reported population, methods and conditions. "
                "Application to another group requires evidence that the population and "
                "measurement protocol match."
            )
            rendered = fr.render_native_instruction(
                record, spec, verbalizer=lambda *_args, text=answer: text
            )
        else:
            rendered = fr.render_native_instruction(record, spec)
        accepted, failed = teacher_rows.admit_verified_supervision(
            [rendered],
            {record.record_id: record},
            {spec.spec_id: spec},
            split_manifest=split if xml else None,
            screen=fc._SCREEN,
            sources={source: xml} if xml else None,
        )
        if failed:
            rejected.update(failed)
            continue
        if xml:
            # A verbatim extraction task cannot answer an arbitrary interpretation question.
            question = (
                "Quote a substantive statement from this article excerpt and explain the "
                "limit on transferring it."
                if role == "train"
                else (
                    "Which reported statement can you substantiate from the extract, and how "
                    "far can it travel?"
                )
            )
            if quote not in spec.visible_evidence:
                raise ValueError("quote not shown")
            # Separate pre-admission extraction view with its own byte identity.
            messages = [
                dict(role="user", content=question + "\n\nEvidence:\n" + spec.visible_evidence),
                dict(role="assistant", content=answer),
            ]
            if quote not in messages[0]["content"] or quote not in messages[1]["content"]:
                raise ValueError("unbound extraction")
        else:
            messages = json.loads(teacher_rows.training_export(accepted))["messages"]
        yield dict(
            messages=messages,
            role=role,
            lineage=record.lineage_group,
            domain=record.domain,
            origin="literature" if xml else "registered",
            family="cross-cutting",
            source=source,
            fact_id=record.record_id,
            verification_basis=rendered.row_sha256,
        )


def push_config(anchors: Row, i: int) -> tuple[str, int, float, float]:
    rng = random.Random(108500 + i)
    mass = rng.randint(58, 95)
    duration = rng.randint(16, 30) / 100
    if i % 2:
        key = "PMC5969005-1"
        mean, sd = map(float, anchors[key]["cells"][3:5])
        height = (mean + sd * rng.uniform(-1, 1)) / 100
    else:
        key = WHITE
        low, _, high = anchors[key]["groups"][str(1 + i // 2 % 2)]["p05_p50_p95"]
        height = rng.uniform(low, high)
    return key, mass, duration, height


def exercises(anchors: Row, projects: Path) -> Iterator[Row]:
    for source in (WHITE, GYM):
        info = anchors[source]
        for code, stats in info["groups"].items():
            lo, mid, high = stats["p05_p50_p95"]
            yield lesson(
                "train",
                source,
                "measurement",
                "cmj" if source == WHITE else "landmine",
                "empirical_summary",
                f"Deposit {info['doi']} reports {info['statistic']}. Group {code} contains "
                f"{stats['n']} records. "
                f"The 5th, 50th and 95th percentiles are {lo:.4f}, {mid:.4f} and "
                f"{high:.4f}. Can I use these as cutoffs for a new team?",
                f"The median is {mid:.4f} and the central 90% of the recorded distribution "
                f"runs approximately from {lo:.4f} to {high:.4f}. "
                "Repeated efforts can contribute more than once. These are descriptive "
                "record percentiles. They do not establish athlete percentiles, "
                "performance standards or decision thresholds for another population.",
                anchor=source,
            )
    for key in ("PMC7824153-2", "PMC7824153-3"):
        a = anchors[key]
        label, one, two, cv, icc, sem = a["cells"]
        yield lesson(
            "train",
            key.split("-")[0],
            "measurement",
            "imtp" if key.endswith("3") else "cmj",
            "literature",
            f"In {a['doi']}, table {a['table']}, {a['scope']}, the row for {label} "
            f"reports means ± SD of {one} and {two}. CV is {cv}%, ICC {icc}, SEM {sem}. "
            "How should these be read?",
            f"The ICC of {icc} concerns relative reliability. The CV of {cv}% expresses "
            f"variation relative to the scale of the measurement. The SEM of {sem} is "
            "in the reported measurement unit. "
            "These intrasession estimates do not establish between-day error for a "
            "different cohort or the smallest change that matters to a player.",
            anchor=key,
        )
    for i in range(72):
        key, mass, duration, height = push_config(anchors, i)
        data = mechanics(projects, mass, height, duration)
        force = round(data["force"], 6)
        net = force - mass * 9.80665
        if abs(net * duration - data["impulse"]) > 1e-5:
            raise ValueError("rounding changed impulse")
        yield lesson(
            "train",
            "vertical-push",
            "biomechanics",
            "cmj",
            "biosyngen",
            f"A simplified vertical push starts from rest. A {mass} kg point mass "
            f"receives a constant upward support force of {force} N for {duration} s. "
            "Use gravity 9.80665 m/s². Explain the net impulse and final vertical "
            "speed.",
            "Subtract weight from support force. The net upward force is approximately "
            f"{net:.3f} N. Multiplying by {duration} s gives {data['impulse']:.3f} N·s "
            f"of upward impulse. Dividing by {mass} kg gives {data['velocity']:.4f} m/s "
            "upward from rest. "
            "This prescribed push illustrates propulsion only. It cannot identify "
            "muscle forces or the shape of a measured countermovement.",
            anchor=key,
            parameters=dict(mass=mass, duration=duration, height=height),
        )
    for i in range(40):
        minutes = 13 + i
        rate = 74 + (i * 7) % 53
        distance = minutes * rate
        actual = calculate_relative_distance(
            float(distance), float(minutes), distance_unit=METER, duration_unit=MINUTE
        )
        if not math.isclose(actual, rate, rel_tol=1e-12):
            raise ValueError("rate replay")
        yield lesson(
            "train",
            "match-interval",
            "external_load",
            "exposure",
            "registered",
            f"A substitute covered {distance} m in {minutes} valid minutes of a 90 "
            "minute fixture. Which denominator belongs in relative distance?",
            f"Use the player's {minutes} minutes of valid exposure. The distance rate "
            f"is {distance} m divided by {minutes} min, or {rate} m/min. Dividing by "
            "the fixture duration would count time off the field. This average hides "
            "the timing of individual efforts.",
        )
    for i in range(160):
        n = 17 + i
        if i % 2:
            q = (
                f"A library packs {n} books in boxes of 12. How many boxes are needed and "
                "how many spaces are left?"
            )
            boxes = (n + 11) // 12
            a = (
                f"Use {boxes} boxes. They provide {boxes * 12} spaces in total. After "
                f"packing {n} books there are {boxes * 12 - n} empty spaces. A partly "
                "filled box still counts as one box."
            )
        else:
            q = (
                "Write these values from least to greatest, then explain the middle value. "
                f"{n + 9}, {n - 5}, {n}, {n + 1}, {n - 2}."
            )
            a = (
                f"{n - 5}, {n - 2}, {n}, {n + 1}, {n + 9}. The median is {n}. Two values "
                "lie below it and two lie above it, so the middle position is unambiguous."
            )
        yield lesson(
            "train", "packing" if i % 2 else "order", "retention", "general", "synthetic", q, a
        )


def held_out() -> Iterator[Row]:
    for key, (metric, method, _alternate, unit, base) in TASKS.items():
        for i in range(3):
            value = round(base * (0.93 + i * 0.05), 3) if key != "ift_30_15" else 17.0 + i * 0.5
            u = unit.display_label
            yield lesson(
                "development",
                "missing-visit",
                "measurement",
                key,
                "synthetic",
                f"At visit {i + 2} a participant had {metric} of {value} {u} using "
                f"{method}. The next visit was cancelled. What was recorded at visit "
                f"{i + 2}?",
                f"The recorded result at the requested visit was {value} {u} using "
                f"{method}. Cancellation of a later visit leaves the original measurement "
                "available but prevents a comparison with the cancelled visit.",
            )
            yield lesson(
                "development",
                "missing-visit",
                "measurement",
                key,
                "synthetic",
                f"At visit {i + 2} a participant had {metric} of {value} {u} using "
                f"{method}. The next visit was cancelled. What happened to this measure by "
                "the missed visit?",
                f"The earlier observation is {value} {u}. There is no observation at the "
                "requested endpoint, so neither direction nor magnitude of change is "
                "known. Obtain a matching follow-up rather than carrying the earlier "
                "result forward.",
            )
            yield lesson(
                "validation",
                "different-people",
                "longitudinal",
                key,
                "synthetic",
                f"Two different players recorded {metric} of {value} {u} and {base:g} {u} "
                f"in the same session using {method}. Which player does the second "
                "observation describe?",
                f"The second reading, {base:g} {u}, belongs to the second player. The first "
                f"player's result was {value} {u}. This is a cross-sectional record, so the "
                "ordering of the entries does not indicate time.",
            )
            yield lesson(
                "validation",
                "different-people",
                "longitudinal",
                key,
                "synthetic",
                f"Two different players recorded {metric} of {value} {u} and {base:g} {u} "
                f"in the same session using {method}. Did the first player improve?",
                f"Both readings describe the same session. The first player's {value} {u} "
                f"can be reported separately from the other player's {base:g} {u}. "
                "Improvement requires repeated observations of the first player under "
                "comparable conditions.",
            )


def transfer() -> Iterator[Row]:
    """Independent holdout problems with no training-player or calendar bindings."""
    for key, (metric, method, alternate, unit, base) in TASKS.items():
        u = unit.display_label
        for same in (False, True):
            other = method if same else alternate
            for role in ("development", "validation"):
                if role == "development":
                    q = (
                        f"Consider a log of {metric}. The instrument team describes the first "
                        f"procedure as {method} and the repeat as {other}. No equivalence "
                        "study is available. Which action should the analyst take before "
                        "estimating a within-player difference? All other conditions match."
                    )
                    a = (
                        f"The procedure is unchanged ({method}). Use the two readings in {u} "
                        "for a signed follow-up minus baseline comparison once the observations "
                        "are supplied. An inference about meaningful improvement needs "
                        "separate evidence."
                        if same
                        else f"Withhold the difference. Moving from {method} to {other} "
                        "changes the "
                        f"measurement conditions. Keep the readings in {u} separately and obtain "
                        "a validated bridge or a repeat with the original setup."
                    )
                else:
                    q = (
                        f"In an archive of {metric} the reference visit used {method}. A second "
                        f"record for the same participant shows {base:g} {u} using {other}. "
                        "All other procedures match. Without a conversion study, can the second "
                        "record enter a direct change analysis? Explain without inventing the "
                        "baseline."
                    )
                    a = (
                        f"Yes. Both visits used {method}. The follow-up of {base:g} {u} can enter "
                        "a like-for-like comparison. The numerical difference still requires "
                        "the missing first value."
                        if same
                        else f"No. The second observation of {base:g} {u} used {other}, "
                        "whereas the "
                        f"first used {method}. Retain each under its own procedure. A direct "
                        "comparison requires a justified equivalence or bridge."
                    )
                yield lesson(
                    role,
                    "protocol-audit" if role == "development" else "archive-selection",
                    "measurement",
                    key,
                    "synthetic",
                    q,
                    a,
                    pair=f"{role}-{key}",
                    decision="change" if same else "abstain",
                    endpoint=None,
                )


def audit(rows: list[Row]) -> None:
    roles: dict[str, str] = {}
    prompts = set()
    pairs: dict[str, set[str]] = {}
    for row in rows:
        role = row["role"]
        for tag in ("lineage", "anchor", "source"):
            if tag in row and roles.setdefault(row[tag], role) != role:
                raise ValueError("cross-role lineage")
        prompt = row["messages"][0]["content"]
        if prompt in prompts or any(marker in prompt for marker in ("<|im_start|>", "<|im_end|>")):
            raise ValueError("duplicate or invalid prompt")
        prompts.add(prompt)
        if "pair" in row:
            pairs.setdefault(row["pair"] + row.get("view", "native"), set()).add(row["decision"])
            if row["decision"] == "abstain" and row["endpoint"] is not None:
                raise ValueError("refused computation")
    if any(v != {"change", "abstain"} for v in pairs.values()):
        raise ValueError("incomplete twins")


def account(tokenizer: Any, row: Row) -> None:
    row["id"] = sha256(canonical(row))
    encoded = student_worker.encode(tokenizer, row, 4096)
    row.update(
        tokens=len(encoded.tokens), supervised=encoded.supervised, final_tokens=encoded.supervised
    )


def summary(rows: list[Row]) -> Row:
    result: Row = {
        "rows": len(rows),
        "tokens": sum(r["tokens"] for r in rows),
        "supervised": sum(r["supervised"] for r in rows),
        "lineages": len({r["lineage"] for r in rows}),
    }
    for k in ("family", "domain", "origin"):
        groups = {}
        for label in sorted({r[k] for r in rows}):
            group = [r for r in rows if r[k] == label]
            groups[label] = [
                len(group),
                sum(r["tokens"] for r in group),
                sum(r["supervised"] for r in group),
            ]
        result[k] = groups
    lengths = [r["final_tokens"] for r in rows]
    result["final_min_median_p90_max"] = [
        min(lengths),
        statistics.median(lengths),
        statistics.quantiles(lengths, n=10, method="inclusive")[8],
        max(lengths),
    ]
    return result


def build(output: Path, etl: Path, evidence: Path, projects: Path) -> None:
    outside_repositories(output)
    output.mkdir(parents=True, mode=0o700, exist_ok=True)
    revision = "cdbee75f17c01a7cc42f958dc650907174af0554"
    tokenizer = import_module("transformers").AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-4B-Instruct-2507", revision=revision, local_files_only=True
    )
    anchors = {**measured(etl), **papers(evidence)}
    manifest: Row = {
        "version": "res1085-1",
        "tokenizer": revision,
        "anchors": anchors,
        "training": "NOT_ADMITTED",
        "split_digest": sha256(canonical(fc.load_split())),
        "origin_terms": {
            "synthetic": "original procedural, private pre-admission",
            "biosyngen": "Apache-2.0 mechanics, CC BY 4.0 anchors",
            "literature": "see per-source licence and attribution",
            "registered": "repo-authored, see operation and source",
            "empirical_summary": "CC BY 4.0 aggregate, see deposit",
        },
        "excluded_roles": ["screen", "protected", "reserve"],
        "splits": {},
    }
    rows = list(science(evidence, manifest))
    print("science", len(rows), flush=True)
    rows.extend(comparisons(anchors))
    rows.extend(exercises(anchors, projects))
    rows.extend(held_out())
    rows.extend(transfer())
    bank = [
        b2_corpus.Prepared(t) for c in cases.build_cases() for t in (c.question, c.reference_answer)
    ]
    kept = []
    exclusions: Row = {}
    seen = set()
    for row in rows:
        key = sha256(canonical(row))
        prompt = row["messages"][0]["content"]
        text = "\n".join(m["content"] for m in row["messages"])
        if prompt in seen:
            exclusions[key] = "duplicate prompt"
            continue
        turns = [b2_corpus.Prepared(m["content"]) for m in row["messages"]]
        if any(b2_corpus.screen(t, other) != "NONE" for t in turns for other in bank):
            exclusions[key] = "exposed prompt overlap"
            continue
        if hits := fc._SCREEN.substantive(text):
            exclusions[key] = hits
            continue
        account(tokenizer, row)
        seen.add(prompt)
        kept.append(row)
    # A rejection drops both members of a comparison.
    pairs = Counter(r["pair"] + r.get("view", "native") for r in kept if "pair" in r)
    kept = [r for r in kept if "pair" not in r or pairs[r["pair"] + r.get("view", "native")] == 2]
    manifest["excluded"] = exclusions
    audit(kept)
    if not set(TASKS) <= {r["family"] for r in kept if r["role"] == "train"}:
        raise ValueError("missing training family")
    for role in ("train", "development", "validation"):
        group = sorted((r for r in kept if r["role"] == role), key=lambda x: x["id"])
        data = b"".join(canonical(r) + b"\n" for r in group)
        report = summary(group)
        report.update(sha256=sha256(data), bytes=len(data))
        manifest["splits"][role] = report
        publish(output / f"{role}.jsonl", data)
        print(role, len(group), report["tokens"], report["supervised"], report["sha256"])
    publish(output / "manifest.json", canonical(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--etl", type=Path, default=Path("/mnt/e/Data/Datasets/DynamisETL"))
    parser.add_argument(
        "--evidence", type=Path, default=Path.home() / ".local/share/dynamislm-evidence"
    )
    parser.add_argument("--projects", type=Path, default=Path.home() / "projects")
    build(**vars(parser.parse_args()))
