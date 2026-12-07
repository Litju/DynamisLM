"""Replay the accepted RES-832 archive and describe errors without running inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import fmean, median
from tempfile import TemporaryDirectory
from typing import Any

from projects.action.contracts import a02_v3_contract as v3
from projects.action.evaluation import a1_v2_score
from projects.action.operations import a1_cases, a1_run, a1_v2

ARCHIVE_SHA256 = "f74d0deb0d0a5907f213d22404b04394f99b7f9dad431fc9bcc071034aa9e130"
FIELDS = (
    "structured_valid",
    "exact",
    "acceptable",
    "prospective_semantic_acceptable",
    "analysis_class",
    "operation",
    "observation_set_exact",
    "observation_f1",
    "measurement_claim_exact",
    "relationship_claim_exact",
    "target_claims_exact",
)
JOINT_FIELDS = (
    "analysis_class",
    "operation",
    "observation_set_exact",
    "measurement_claim_exact",
    "relationship_claim_exact",
)
GROUP_FIELDS = {
    "parse_status": "parse",
    "observation_error": "selection",
    "disposition": "disposition",
    "joint": "joint_exact_bits",
    "measurement_transition": "measurement_confusion",
    "relationship_transition": "relationship_confusion",
    "termination": "termination",
    "raw_sha256": "raw_signatures",
    "action_signature": "action_signatures",
}


def classify(
    case: dict[str, Any], request: dict[str, Any], row: dict[str, Any], gold: dict[str, Any]
) -> None:
    action = row["action"]
    rows = {item["id"]: item for item in v3.visible_request(request)["observations"]}
    expected = set(gold["observation_ids"])
    actual = set(action["observation_ids"]) if action else set()
    row.update(
        subset_selection=case["subset_selection"],
        gold_support_size=len(expected),
        operation_consistent=None,
        selection_all_visible=False,
        wrong_claim_given_correct_analysis_operation=False,
        wrong_claim_given_correct_analysis_operation_support=False,
        missing_latest=False,
        missing_earliest=False,
    )
    row["joint"] = "".join(str(row[key]) for key in JOINT_FIELDS)
    for axis in v3.CLAIM_AXES:
        wanted = "+".join(gold["target_claims"][axis]) or "EMPTY"
        got = ("+".join(action["target_claims"][axis]) or "EMPTY") if action else "UNPARSED"
        row[f"{axis}_transition"] = f"{wanted} -> {got}"
    if action is None:
        row.update(
            disposition="UNPARSED_WITH_HEDGE" if row["hedged"] else "UNPARSED",
            observation_error="UNPARSED",
            action_signature="UNPARSED",
        )
        return
    row["action_signature"] = v3.canonical(action)
    row["operation_consistent"] = action["operation"] == v3.operation_for(
        action["analysis_class"], len(actual)
    )
    correct_pair = bool(row["analysis_class"] and row["operation"])
    wrong_claim = bool(correct_pair and not row["target_claims_exact"])
    row["wrong_claim_given_correct_analysis_operation"] = wrong_claim
    row["wrong_claim_given_correct_analysis_operation_support"] = bool(
        wrong_claim and actual == expected
    )
    row["correct_analysis_operation"] = correct_pair

    if gold["analysis_class"] == v3.NONE:
        disposition = "CORRECT_ABSTENTION" if row["no_action"] else "INAPPROPRIATE_ACTION"
    elif row["no_action"]:
        disposition = "FALSE_ABSTENTION"
    elif gold["operation"] == v3.NONE and action["operation"] != v3.NONE:
        disposition = "INAPPROPRIATE_EXPOSED_OPERATION"
    elif gold["operation"] != v3.NONE and action["operation"] == v3.NONE:
        disposition = "MISSED_EXPOSED_OPERATION"
    else:
        disposition = "TYPED_ACTION"
    row["disposition"] = disposition

    def date(ref: str) -> datetime:
        return datetime.fromisoformat(rows[ref]["date"])

    row["selection_all_visible"] = bool(expected and expected != set(rows) and actual == set(rows))
    if expected:
        row["missing_latest"] = max(date(ref) for ref in expected) not in {date(r) for r in actual}
        row["missing_earliest"] = min(date(ref) for ref in expected) not in {
            date(r) for r in actual
        }
    if actual == expected:
        selection = "EXACT"
    elif not expected:
        selection = "SPURIOUS_SUPPORT"
    elif not actual:
        selection = "EMPTY_SUPPORT"
    elif {rows[r]["measurement"] for r in actual} - {rows[r]["measurement"] for r in expected}:
        selection = "OTHER_MEASUREMENT"
    elif actual > expected:
        selection = "EXTRA_SAME_MEASUREMENT"
    elif actual < expected:
        selection = "MISSING_SAME_MEASUREMENT"
    elif len(actual) == len(expected):
        selection = (
            "SAME_MEASUREMENT_WRONG_DATE_SET"
            if {date(r) for r in actual} != {date(r) for r in expected}
            else "SAME_DATE_SET_WRONG_ROWS"
        )
    else:
        selection = "MIXED_SAME_MEASUREMENT_SUPPORT"
    row["observation_error"] = selection


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    lengths = [row["tokens"] for row in rows]
    return {
        "n": len(rows),
        "field_sums": {field: sum(row[field] for row in rows) for field in FIELDS},
        **{label: dict(Counter(row[key] for row in rows)) for key, label in GROUP_FIELDS.items()},
        "flags": {
            key: sum(bool(row.get(key)) for row in rows)
            for key in (
                "correct_analysis_operation",
                "wrong_claim_given_correct_analysis_operation",
                "wrong_claim_given_correct_analysis_operation_support",
                "operation_consistent",
                "subset_selection",
                "selection_all_visible",
                "missing_latest",
                "missing_earliest",
                "hedged",
                "repeated_fourgram",
                "duplicate_raw",
            )
        },
        "tokens": {
            "min": min(lengths),
            "max": max(lengths),
            "mean": fmean(lengths),
            "median": median(lengths),
        },
    }


def paired(hist: list[dict[str, Any]], operational: list[dict[str, Any]]) -> dict[str, Any]:
    left = {row["case_id"]: row for row in hist}
    right = {row["case_id"]: row for row in operational}
    if len(left) != 48 or left.keys() != right.keys():
        raise ValueError("representation contrast requires all 48 matched cases")
    endpoints = [field for field in FIELDS if field != "observation_f1"]
    return {
        field: {
            **{
                f"{x}{y}": [
                    case
                    for case in sorted(left)
                    if left[case][field] == x and right[case][field] == y
                ]
                for x, y in ((0, 0), (0, 1), (1, 0), (1, 1))
            },
            "cluster_bootstrap": a1_v2_score.contrast(
                {"arm": "R-hist-eq", "rows": hist, "status": "COMPLETE"},
                {"arm": "R-op", "rows": operational, "status": "COMPLETE"},
                field,
            ),
        }
        for field in endpoints
    }


def analyse(archive_path: Path) -> dict[str, Any]:
    with archive_path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("archive differs from the accepted principal evidence")
        handle.seek(0)
        with tarfile.open(fileobj=handle, mode="r:") as archive, TemporaryDirectory() as scratch:
            root = Path(scratch)
            result = analyse_archive(archive, root)
    return {"archive_sha256": ARCHIVE_SHA256, **result}


def analyse_archive(archive: tarfile.TarFile, root: Path) -> dict[str, Any]:
    stage, stage_sha256 = a1_v2.load_principal_stage()
    conditions = {
        row["arm"]: row
        for row in a1_v2.load_manifest()["conditions"]
        if row["role"] == stage["role"]
    }
    names = [m.name for m in archive.getmembers() if m.isfile() and m.name.startswith("runs/")]
    if sorted(names) != sorted(f"runs/{arm}.jsonl" for arm in conditions):
        raise ValueError("unexpected principal archive inventory")
    a1_v2.information_equivalence()
    identity = a1_v2_score.expected_identity()
    tokenizer = a1_v2_score._load_pinned_tokenizer(identity)
    cases_by_arm: dict[str, list[dict[str, Any]]] = {}
    arms: dict[str, Any] = {}
    for arm, condition in conditions.items():
        member = archive.extractfile(f"runs/{arm}.jsonl")
        if member is None:
            raise ValueError(f"missing chain for {arm}")
        with member:
            (root / f"{arm}.jsonl").write_bytes(member.read())
        verified = a1_v2_score.verify_arm(condition, root, identity, tokenizer)
        if verified["status"] != "COMPLETE":
            raise ValueError(f"incomplete chain for {arm}")
        entries = verified["entries"]
        rows = a1_v2_score.score_entries(condition, entries)
        frequencies = Counter(entry["raw_output"] for entry in entries)
        strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row, entry in zip(rows, entries, strict=True):
            case = a1_v2.case_for(condition, row["case_id"])
            request = a1_v2.request_for("R-op", case)
            gold = a1_cases.gold_action(case)
            classify(case, request, row, gold)
            ids = entry["token_ids"]
            grams = [tuple(ids[i : i + 4]) for i in range(len(ids) - 3)]
            row.update(
                gold=gold,
                tokens=len(ids),
                raw_sha256=v3.sha256(entry["raw_output"].encode()),
                repeated_fourgram=len(grams) != len(set(grams)),
                duplicate_raw=frequencies[entry["raw_output"]] > 1,
            )
            strata[row["stratum"]].append(row)
        cases_by_arm[arm] = rows
        arms[arm] = {
            **summary(rows),
            "by_stratum": {name: summary(group) for name, group in sorted(strata.items())},
        }
    all_rows = [row for rows in cases_by_arm.values() for row in rows]
    if len(all_rows) != stage["calls"] or len({row["cluster"] for row in all_rows}) != 24:
        raise ValueError("invalid total coverage")
    return {
        "stage_sha256": stage_sha256,
        "all": summary(all_rows),
        "arms": arms,
        "rows": cases_by_arm,
        "representation_pairs": {
            f"{model}-{decoder}": paired(
                cases_by_arm[f"P-{model}-R-hist-eq-{decoder}"],
                cases_by_arm[f"P-{model}-R-op-{decoder}"],
            )
            for model in ("M0", "M1")
            for decoder in ("N", "C1")
        },
        "by_termination": {
            termination: summary([row for row in all_rows if row["termination"] == termination])
            for termination in sorted({row["termination"] for row in all_rows})
        },
        "candidates": candidate_receipts(tokenizer),
    }


def candidate_receipts(tokenizer: Any) -> dict[str, Any]:
    from types import SimpleNamespace

    names = ("D1-corrected-system", "D1-corrected-system-hist", "D5-three-shot", "D5-three-shot-m0")
    result = {}
    for condition in a1_v2.load_manifest()["conditions"]:
        arm = condition["arm"]
        if arm not in names:
            continue
        tokens = []
        for item in condition["items"]:
            case = a1_v2.case_for(condition, item["case_id"])
            request = a1_v2.request_for(condition["representation"], case)
            messages = a1_v2.render_messages(request, condition["system"], condition["fewshot"])
            if (
                a1_v2.request_sha256(request) != item["request_sha256"]
                or a1_v2.prompt_sha256(messages) != item["prompt_sha256"]
            ):
                raise ValueError(f"{arm} differs from its frozen prompt seal")
            ids, _ = a1_run.prompt_ids(SimpleNamespace(tokenizer=tokenizer), messages)
            tokens.append(len(ids))
        if len(tokens) != 48 or max(tokens) > 4096:
            raise ValueError(f"{arm} has invalid call count or prompt budget")
        result[arm] = {
            "calls": len(tokens),
            "min_prompt_tokens": min(tokens),
            "max_prompt_tokens": max(tokens),
            "condition_sha256": condition["condition_sha256"],
        }
    if set(result) != set(names):
        raise ValueError("frozen diagnostic candidate inventory differs")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyse(args.archive), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
