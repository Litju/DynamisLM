"""Opt-in CPU conformance for the V3 operation and A2 projection contracts."""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import a02_v3_contract as v3  # noqa: E402
from scripts import a03_scientific_admission as admission  # noqa: E402
from scripts import res833_operation_projection as projection  # noqa: E402

BIN = ROOT / "formal/.lake/build/bin"
ABSOLUTE = "SCALAR_ABSOLUTE_CHANGE"
ABS_OPERATION = "dynamislm:registered-operation:longitudinal-absolute-change-v1@1.0.0"


def lean(name: str, inputs: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    checker = BIN / name
    if not checker.is_file():
        raise SystemExit(f"Build first with (cd formal && lake build {name})")
    wire = [v3.canonical(row) + "\n" for row in inputs]
    result = subprocess.run(
        [str(checker)], input="".join(wire), text=True, capture_output=True, check=True
    )
    rows = [v3.json_object(line) for line in result.stdout.splitlines()]
    assert len(rows) == len(wire)
    return rows


def action(analysis: str, operation: str, refs: list[str]) -> dict[str, Any]:
    return {
        "analysis_class": analysis,
        "operation": operation,
        "observation_ids": refs,
        "target_claims": {"measurement": [], "relationship": []},
    }


def inventory() -> tuple[int, int]:
    classes = (*v3.ANALYSIS_CLASSES, v3.NONE)
    cases = [
        {"analysis": analysis, "count": count}
        for analysis in classes
        for count in range(v3.MAX_OBSERVATIONS + 1)
    ]
    assert len(cases) == 204
    outputs = lean("operation_check", cases)
    expanded = []
    for case, output in zip(cases, outputs, strict=True):
        analysis, count = case["analysis"], case["count"]
        expected = ABS_OPERATION if analysis == ABSOLUTE and count == 2 else v3.NONE
        op = v3.operation_for(analysis, count)
        assert op == output["operation"] == expected, case
        if analysis != v3.NONE or count == 0:
            refs = [f"observation-{i + 1}" for i in range(count)]
            expanded.append(({"count": count, "action": action(analysis, op, refs)}, refs))
    check_projection(expanded)
    return len(cases), len(expanded)


def check_projection(cases: list[tuple[dict[str, Any], list[str]]]) -> None:
    outputs = lean("operation_check", (case for case, _ in cases))
    for (case, ids), output in zip(cases, outputs, strict=True):
        raw = v3.format_action(case["action"])
        try:
            projected = projection.project_s_hist(raw, ids, admitted=True)
        except ValueError:
            assert output == {"canonical": False}, case
        else:
            normalized = v3.normalize_action(case["action"])
            assert output == {
                "canonical": True,
                "projection": projected,
                "operation": normalized["operation"],
            }, case
            assert projection.expand_s_min(projected, ids) == normalized, case


def adversarial() -> int:
    ids = ["observation-1", "observation-2"]
    supported = action(ABSOLUTE, ABS_OPERATION, ids)
    partial = action(v3.NONE, v3.NONE, [])
    partial["target_claims"]["measurement"] = ["NUMERICAL_CHANGE"]
    cases = [
        supported,
        action(ABSOLUTE, v3.NONE, ids),
        action(ABSOLUTE, ABS_OPERATION, ids[:1]),
        action(ABSOLUTE, ABS_OPERATION, ids[:1] * 2),
        action(ABSOLUTE, ABS_OPERATION, ["observation-01", ids[1]]),
        action(ABSOLUTE, ABS_OPERATION, ["observation-3", ids[1]]),
        action(v3.NONE, v3.NONE, ids[:1]),
        partial,
        action("SCALAR_RELATIVE_CHANGE", v3.NONE, ids),
        action(v3.NONE, v3.NONE, []),
    ]
    check_projection([({"count": 2, "action": arguments}, ids) for arguments in cases])
    # A native parser accepts this incoherent action; trusted runtime admission refuses it.
    bad = action(v3.NONE, ABS_OPERATION, [])
    raw = v3.format_action(bad)
    assert v3.parse_action(raw, []) == bad
    bound = admission.BoundRequest("SYNTHETIC RES-833", None, ())
    runtime = admission.submit_scientific_action_v3(bound, raw)
    assert runtime.outcome == "REFUSED"
    assert "V3_OPERATION_ANALYSIS_MISMATCH" in runtime.reason_codes
    # Conversely, V3 field coherence alone does not authorize an unavailable analysis.
    unavailable = v3.format_action(action("SCALAR_RELATIVE_CHANGE", v3.NONE, []))
    assert projection.project_s_hist(unavailable, [], admitted=True)
    assert admission.submit_scientific_action_v3(bound, unavailable).outcome == "REFUSED"
    return len(cases) + 2


def generated_rows(paths: list[Path]) -> int:
    rows = [
        v3.json_object(line)
        for path in paths
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    binding, projections = [], []
    for row in rows:
        request, gold = row["request"], row["gold_action"]
        visible = v3.json_object(row["messages"][-1]["content"])[v3.REQUEST_KEY]
        assert visible == row["visible_request"] == v3.visible_request(request)
        ids = [observation["id"] for observation in visible["observations"]]
        assert v3.parse_action(row["target_text"], ids) == gold
        assert projection.expand_s_min(row["s_min_projection"], ids) == gold
        projections.append(({"count": len(ids), "action": gold}, ids))
        binding.append(
            {
                "rows": request["observations"],
                "visible": visible["observations"],
                "refs": gold["observation_ids"],
            }
        )
    if rows:
        check_projection(projections)
        outputs = lean("binding_check", binding)
        for row, output in zip(rows, outputs, strict=True):
            indices = sorted(row["intent_record"]["observation_indices"])
            assert output == {
                "inventory": True,
                "parse": "ok",
                "selected": [i - 1 for i in indices] or None,
            }, row["example_id"]
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path, nargs="*", help="generated V4 audit JSONL files")
    args = parser.parse_args()
    cases, projections = inventory()
    print(
        v3.canonical(
            {
                "status": "PASS",
                "registry_pairs": cases,
                "canonical_projections": projections,
                "adversarial_cases": adversarial(),
                "generated_rows": generated_rows(args.audit),
            }
        )
    )


if __name__ == "__main__":
    main()
