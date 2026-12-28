"""Private L0-L3 projection. Model export reads only the compiled tasks."""

from __future__ import annotations

import argparse
import json
import math
from importlib import import_module
from pathlib import Path
from typing import Any

from projects.football import corpus as c
from projects.football.cases import build_cases
from projects.football.corpus_sources import WHITE, digest
from projects.harness.ledger import canonical, publish, sha256
from projects.harness.runner import outside_repositories
from projects.science import fact_corpus as fc
from projects.science import fact_records as fr

ROLES = ("train", "development", "validation")


def parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    pa = import_module("pyarrow")
    sink = pa.BufferOutputStream()
    import_module("pyarrow.parquet").write_table(
        pa.Table.from_pylist(rows), sink, compression="zstd"
    )
    publish(path, sink.getvalue().to_pybytes())


def signals(root: Path, anchor: dict[str, Any]) -> list[dict[str, Any]]:
    """Check the distributed acceleration/velocity relation. No contact-event inference."""
    db = import_module("duckdb")
    integrate = import_module("scipy.integrate")
    np = import_module("numpy")
    if digest(Path(anchor["path"])) != anchor["sha256"]:
        raise ValueError("White deposit differs")
    with np.load(anchor["path"], allow_pickle=False) as z:
        rows = [
            dict(trial=i, subject=int(subject), condition=int(code), height_m=float(value))
            for i, (subject, code, value) in enumerate(
                zip(z["subject_ids"], z["condition_labels"], z["jump_height"], strict=True)
            )
        ]
    parquet(root / "L2-empirical.parquet", rows)
    store = Path(anchor["path"]).parents[3]
    checked = []
    for file in sorted((store / "gold" / WHITE).rglob("*.cmj_force_derived.parquet"))[::64]:
        before = digest(file)
        data = db.sql(
            "select * from read_parquet(?) order by sample_index", params=[str(file)]
        ).fetchnumpy()
        times = data["t_rel_ns"] * 1e-9
        velocity = data["velocity_m_s"]
        predicted = integrate.cumulative_trapezoid(data["acceleration_m_s2"], times, initial=0)
        residual = float(np.max(np.abs(predicted - (velocity - velocity[0]))))
        if not np.allclose(np.diff(times), 0.001) or not math.isfinite(residual) or residual > 1e-5:
            raise ValueError((file, residual))
        checked.append(
            dict(path=str(file), sha256=before, samples=len(times), max_error_m_s=residual)
        )
    if not checked:
        raise ValueError("missing ETL signal derivatives")
    return checked


def published(anchors: c.Row) -> dict[str, Any]:
    result = {}
    for key, a in anchors.items():
        if "cells" not in a:
            continue
        cells = a["cells"]
        if a["table"] == 1:
            mean, sd = map(float, cells[3:5])
            statistic = "men, mean and SD"
            error = {}
        else:
            mean, sd = map(float, cells[1].split(" ± "))
            statistic = "trial one, mean and SD"
            error = dict(cv_percent=float(cells[3]), icc=float(cells[4]), sem=float(cells[5]))
        result[key] = dict(
            statistic=statistic,
            mean=mean,
            sd=sd,
            unit="N" if key.endswith("-3") else "cm",
            uncertainty=error,
            population=a["scope"],
            n=14 if a["table"] == 1 else 112,
            role="indirect measurement evidence",
            metric=cells[0],
            table=a["table"],
        )
    return result


def layers(source: Path, output: Path, evidence: Path) -> None:
    outside_repositories(output)
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    m = json.loads((source / "manifest.json").read_bytes())
    rows: list[c.Row] = []
    for role in ROLES:
        raw = (source / f"{role}.jsonl").read_bytes()
        if sha256(raw) != m["splits"][role]["sha256"]:
            raise ValueError("source split changed")
        rows.extend(json.loads(line) for line in raw.splitlines())
    c.audit(rows)
    if m["split_digest"] != sha256(canonical(fc.load_split())):
        raise ValueError("split drift")
    anchors = m["anchors"]
    checks = signals(output, anchors[WHITE])
    publish(
        output / "L0.json",
        canonical(
            dict(
                sources=m["sources"],
                anchors=anchors,
                signals=checks,
                split=m["split_digest"],
                admission=m["training"],
                terms=m["origin_terms"],
            )
        ),
    )
    wanted = {r["fact_id"] for r in rows if "fact_id" in r}
    facts = {
        r.record_id: fr.to_dict(r)
        for r in [*fc.supply(evidence, 4), *fc.engine_records()]
        if r.record_id in wanted
    }
    if set(facts) != wanted:
        raise ValueError("missing source facts")
    publish(
        output / "L1.json",
        canonical(
            dict(
                facts=facts,
                parameters=anchors,
                published=published(anchors),
                formula=(
                    "One-dimensional constant push from rest. "
                    "Net impulse equals mass times velocity change."
                ),
                assumptions=(
                    "Independent design points. CMJ heights use the male column mean "
                    "plus or minus one SD or White condition-specific 5th to 95th "
                    "percentiles, sampled uniformly. Force examples use IMTP trial "
                    "one mean plus or minus 0.75 SD. No fitted joint model."
                ),
            )
        ),
    )
    print("facts", len(facts), flush=True)
    fc._enter(evidence, fc.load_split())
    worlds: dict[str, Any] = {}
    for _ in c.comparisons(anchors, worlds):
        pass
    compiled(rows, output, worlds)


def general() -> list[c.Row]:
    """General problems with distinct constructions and complete reasoning."""
    import datetime as dt
    from fractions import Fraction

    tasks = []
    for n in range(1, 33):
        a, b = 3 + n % 7, 7 + n
        time = dt.datetime(2027, 1, 1, 7 + n % 10, n % 60)
        end = time + dt.timedelta(minutes=43 + n)
        fraction = Fraction(a, a + b)
        for family, q, answer in (
            (
                "clock",
                f"A meeting begins at {time:%H:%M} and lasts {43 + n} minutes. When does it "
                "finish?",
                f"It finishes at {end:%H:%M}. Add {43 + n} to the starting minute, "
                f"{time.minute}. The sum is {time.minute + 43 + n} minutes past "
                f"{time.hour:02d}:00. Express each complete hour as 60 minutes and keep the "
                "remainder as minutes.",
            ),
            (
                "chance",
                f"A sealed bag contains {a} black and {b} green counters. One counter is "
                "selected uniformly. What is the probability it is black?",
                f"There are {a + b} counters in total and {a} favorable outcomes. Every "
                f"counter has equal probability of being drawn, so divide {a} by {a + b}. "
                f"In simplest terms the probability is {fraction}.",
            ),
            (
                "logic",
                f"All {a + b} notebooks on shelf {n} are blue. I have a blue notebook. Does "
                "it follow that it came from that shelf?",
                f"No. The rule specifies the color of books on shelf {n}. It leaves open "
                "whether other shelves also hold blue notebooks. Color alone therefore "
                "cannot establish the shelf of origin.",
            ),
            (
                "inverse",
                f"A machine adds {n} to an input and multiplies the sum by {a}. The output "
                f"is {a * (b + n)}. Recover the input and check it.",
                f"Undo multiplication first. Dividing {a * (b + n)} by {a} gives {b + n}. "
                f"Subtract {n} to recover {b}. As a check, adding {n} back to {b} and "
                f"multiplying by {a} returns {a * (b + n)}.",
            ),
            (
                "budget",
                f"A shop charges a single delivery fee of {a} euros plus {n} euros per "
                f"item. I order {b} items. How much is due?",
                f"The items cost {b} times {n} euros, which is {b * n} euros. Delivery is "
                f"charged once for the order. Adding {a} euros gives a total of {b * n + a} "
                "euros.",
            ),
        ):
            tasks.append(c.lesson("train", family, "retention", "general", "synthetic", q, answer))
    return tasks


def archive_tasks(worlds: dict[str, Any]) -> list[c.Row]:
    """Structural validation only: select outside dates around an intervening test."""
    from dataclasses import replace
    from decimal import Decimal

    from scripts.a03_scientific_admission import submit_scientific_action_v3

    from dynamislm import AthleteIdentity, InstanceIdentifier, build_longitudinal_record
    from dynamislm.longitudinal.models import LongitudinalRecordOrigin
    from projects.action.contracts import a02_v3_contract as v3
    from projects.football import cases, world
    from projects.football.worker import _format_claim_authority, _format_result

    w = world.build_world()
    rows = []
    for family, (metric, first, second, unit, base) in c.TASKS.items():
        group = "archive-" + family.replace("_", "-")
        athlete = AthleteIdentity(InstanceIdentifier("athlete", group))
        values = (
            [round(base * f, 3) for f in (1.04, 1.02, 0.98)]
            if family != "ift_30_15"
            else [17.0, 18.0, 17.5]
        )
        for valid in (True, False):
            methods = [first, second, first if valid else second]
            entries = []
            for n, label in enumerate(("test_w1_md4", "test_w2_mdp2", "test_w3_md2")):
                session = replace(
                    w.sessions[label], session_id=InstanceIdentifier("session", f"{group}-{n}")
                )
                ident = "record-" + sha256(methods[n].encode())[:8]
                entries.append(
                    world.make_entry(
                        key=f"{group}-{n}-{ident}",
                        athlete=athlete,
                        team=w.team,
                        season=w.season,
                        season_ctx=w.season_context,
                        session=session,
                        target_match=None,
                        metric_key=group,
                        test_family_key=family.replace("_", "-"),
                        protocol_key=ident,
                        device_key=ident,
                        estimator_key=ident,
                        value=values[n],
                        unit=unit,
                        observed_at=session.start_at,
                        binding=w.canonical_binding,
                    )
                )
            record = build_longitudinal_record(
                athlete=athlete,
                entries=entries,
                origin=LongitudinalRecordOrigin.SYNTHETIC_DETERMINISTIC,
            )
            question = (
                f"Audit the {metric} series for this athlete. In time order the procedures "
                f"were {methods[0]}, {methods[1]}, {methods[2]}. Only the earliest and "
                "latest visits are requested. There is no calibration bridge. Submit an "
                "action for the signed difference if justified, otherwise abstain."
            )
            bound = cases._bound(question, entries, (record,))
            operation = cases._v3_change_action(["observation-1", "observation-3"])
            attempt = submit_scientific_action_v3(bound, v3.format_action(operation))
            action = operation if valid else cases._v3_none_action()
            raw = v3.format_action(action)
            actual = submit_scientific_action_v3(bound, raw)
            if valid:
                if actual.result is None or not actual.operation_executed:
                    raise ValueError("archive execution failed")
                result = actual.result.estimates[0]
                delta = Decimal(str(values[-1])) - Decimal(str(values[0]))
                if result.unit != unit or not math.isclose(float(result.value), float(delta)):
                    raise ValueError("wrong archive change")
                endpoint = f"{delta:+f} {unit.display_label}"
                answer = (
                    f"Report {endpoint} for the requested interval. The first and last "
                    f"records both use {first}. The middle visit is outside the requested "
                    "operands. The numerical result alone does not explain its cause."
                )
            else:
                if (
                    attempt.outcome != "REFUSED"
                    or attempt.operation_executed
                    or actual.outcome != "ABSTAINED"
                ):
                    raise ValueError("archive refusal failed")
                endpoint = None
                answer = (
                    f"Keep {values[0]} {unit.display_label} under {first} separate from "
                    f"{values[-1]} {unit.display_label} under {second}. A missing bridge "
                    "blocks this change. Using the middle visit would answer another question."
                )
            request = v3.visible_request(bound.model_request())
            receipt = dict(
                outcome=actual.outcome,
                result=_format_result(actual),
                claim_authority=_format_claim_authority(actual),
                execution_authorized=actual.execution_authorized,
                operation_executed=actual.operation_executed,
                reason_codes=list(actual.reason_codes),
            )
            decision = "change" if valid else "abstain"
            key = group + "-" + decision
            worlds[key] = dict(
                request=request,
                methods=methods,
                action=action,
                receipt=receipt,
                operands=["observation-1", "observation-3"],
            )
            r = c.lesson(
                "validation",
                "outer-visits",
                "longitudinal",
                family,
                "synthetic",
                canonical(request).decode(),
                answer,
                pair=group,
                world=key,
                endpoint=endpoint,
                decision=decision,
                objective="tools",
                view="trajectory",
                tools=[dict(type="function", function=v3.build_tool_schema())],
            )
            r["messages"][1:1] = [
                dict(role="assistant", content=raw),
                dict(role="tool", content=canonical(receipt).decode()),
            ]
            r["task_id"] = sha256(canonical(r))
            rows.append(r)
    return rows


def compiled(rows: list[c.Row], output: Path, worlds: dict[str, Any]) -> None:
    """Pair tool requests with the original authority output and practitioner interpretation."""
    from collections import Counter

    from projects.action.contracts import a02_v3_contract as v3
    from projects.science.b2_recovery_screen import ExclusionScreen

    bank = ExclusionScreen(
        {
            f"{k}-{i}": value
            for i, item in enumerate(build_cases())
            for k, value in enumerate((item.question, item.reference_answer))
        }
    )
    actions = {(r["pair"], r["decision"]): r for r in rows if r.get("view") == "action"}
    anchors = json.loads((output / "L0.json").read_bytes())["anchors"]
    push_seeds = {c.push_config(anchors, i): 108500 + i for i in range(72)}
    tasks = []
    counts: Counter[str] = Counter()
    for row in sorted(rows + general(), key=lambda r: sha256(canonical(r))):
        r = dict(row)
        if r.get("view") == "action":
            continue
        # Historical constructors with premises stronger than those in the prompt.
        if r.get("fact_id") in {
            "engine-sft-1029-12",
            "engine-refusal-rsa-fatigue",
            "engine-refusal-ift-mss",
            "engine-refusal-ift-mas",
        }:
            continue
        family = r["family"]
        if r.get("view") == "synthesis":
            # Subsample only whole tool twins. Keep both assignments of the reference method.
            if int(r["pair"].split("-")[-1]) // 2 % 5 == 4:
                continue
            key = r["pair"] + "-" + r["decision"]
            call = actions[r["pair"], r["decision"]]
            request = dict(
                role="user",
                content="Submit one tool call or an explicit no-action request.\n"
                + canonical(worlds[key]["request"]).decode(),
            )
            proposal = dict(role="assistant", content=v3.format_action(worlds[key]["action"]))
            if (
                json.loads(call["messages"][0]["content"].split("\n", 1)[1])["question"]
                != worlds[key]["request"]["question"]
            ):
                raise ValueError("tool prompt changed")
            receipt = worlds[key]["receipt"]
            if receipt["operation_executed"] != (r["decision"] == "change"):
                raise ValueError("tool decision changed")
            r["messages"] = [
                request,
                proposal,
                dict(role="tool", content=canonical(receipt).decode()),
                r["messages"][1],
            ]
            r["tools"] = [dict(type="function", function=v3.build_tool_schema())]
            r["view"] = "trajectory"
            r["world"] = key
            r["objective"] = "tools"
        elif r["domain"] == "retention":
            r["objective"] = "retention"
            if not r.get("id") and fc._SCREEN.substantive(
                " ".join(m["content"] for m in r["messages"])
            ):
                continue
        elif r["origin"] in ("literature", "empirical_summary"):
            r["objective"] = "knowledge"
            if "source" in r:
                user, reply = r["messages"]
                quote = reply["content"].split("“", 1)[1].rsplit("”", 1)[0]
                if not quote or quote not in user["content"]:
                    raise ValueError("quotation cannot be recovered")
                boundary = (
                    "For a method, check whether its assumptions hold in the new setting. "
                    "Before transferring a numerical estimate, check population, "
                    "measurement protocol and uncertainty."
                    if r["role"] == "train"
                    else "A general principle may apply wherever its assumptions hold. "
                    "Extending a study estimate requires evidence about the new cohort "
                    "and the measurement procedure."
                )
                r["messages"] = [user, dict(role="assistant", content=f"“{quote}” {boundary}")]

        else:
            r["objective"] = "reasoning"
        if "pair" in r and r["role"] == "train":
            r["world"] = r["pair"] + "-" + r["decision"]
            if r["decision"] == "change":
                obs = worlds[r["world"]]["observations"]
                start, end = [o for o in obs if o["id"] in worlds[r["world"]]["operands"]]
                answer = (
                    f"The signed change in {c.TASKS[family][0]} is {r['endpoint']}. "
                    f"The follow-up reading was {end['value']:g} {end['unit']} and "
                    f"the baseline was {start['value']:g} {start['unit']}. "
                    "This is a numerical difference only. Deciding whether it exceeds "
                    "measurement error needs repeatability evidence under these conditions. "
                    "The two readings alone cannot establish a training effect."
                )
                r["messages"] = [*r["messages"][:-1], dict(role="assistant", content=answer)]
            if r["decision"] == "abstain":
                r["blocked_operation"] = r.pop("operation")
                r["blocked_reasons"] = r.pop("reasons")
                r["reasons"] = worlds[r["world"]]["receipt"]["reason_codes"]
            if not r.get("tools"):
                index = int(r["pair"].split("-")[-1])
                if index % 4 == 3:
                    other = (
                        "medicine ball distance of 4.8 m"
                        if family != "medicine_ball_throw"
                        else "10 m sprint time of 1.84 s"
                    )
                    user, reply = r["messages"]
                    r["messages"] = [
                        dict(
                            role="user",
                            content=f"The same log also contains a {other}. " + user["content"],
                        ),
                        dict(
                            role="assistant",
                            content=f"Exclude the {other} because it measures a different outcome. "
                            + reply["content"],
                        ),
                    ]
        if r.get("parameters"):
            p = r["parameters"]
            r["seed"] = push_seeds[r["anchor"], p["mass"], p["duration"], p["height"]]
            r["world"] = r["id"]
            worlds[r["id"]] = dict(
                seed=r["seed"],
                parameters=r["parameters"],
                anchor=r["anchor"],
                assumption="constant push from rest",
            )
        if r["role"] == "train" and r["origin"] == "literature" and "source" in r:
            # Cap contributions by study family to limit repetitive extraction prompts.
            if counts[r["lineage"]] >= 12:
                continue
            counts[r["lineage"]] += 1
        if any(bank.substantive(m["content"]) for m in r["messages"] if m["role"] != "tool"):
            continue
        for field in ("id", "action", "tokens", "supervised", "final_tokens"):
            r.pop(field, None)
        r["task_id"] = sha256(canonical(r))
        tasks.append(r)
    archive = archive_tasks(worlds)
    for r in archive:
        text = "\n".join(m["content"] for m in r["messages"] if m["role"] != "tool")
        if bank.substantive(text) or fc._SCREEN.substantive(text):
            raise ValueError("archive contamination")
    tasks.extend(archive)
    c.audit(tasks)
    publish(output / "L2-worlds.json", canonical(worlds))
    publish(output / "L3.jsonl", b"".join(canonical(r) + b"\n" for r in tasks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--evidence", type=Path, default=Path.home() / ".local/share/dynamislm-evidence"
    )
    layers(**vars(parser.parse_args()))
