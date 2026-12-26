"""RES-1048: every repair has a disposition that points at live code and live tests."""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs/research/RES-1048"


def _defined(path: Path) -> set[str]:
    kinds = (ast.FunctionDef, ast.ClassDef)
    return {n.name for n in ast.parse(path.read_bytes()).body if isinstance(n, kinds)}


def test_each_repair_is_dispositioned_against_live_code_and_tests() -> None:
    record = json.loads((FOLDER / "repair-disposition.json").read_text(encoding="utf-8"))
    planned = json.loads((FOLDER / "repair-ledger.json").read_text(encoding="utf-8"))["repairs"]
    assert [r["id"] for r in record["repairs"]] == [r["id"] for r in planned]
    for repair in record["repairs"]:
        assert repair["disposition"] in {"FIXED", "NOT_A_DEFECT", "SPECIFIC_UNRESOLVED"}
        assert repair["evidence"] and repair["code"]
        # A repair counts as fixed only with a behaviour test. Open work must be named.
        assert repair["tests"] if repair["disposition"] == "FIXED" else repair["remaining"]
        for reference in (*repair["code"], *repair["tests"]):
            path, _, symbol = reference.partition("::")
            assert (ROOT / path).is_file(), reference
            assert not symbol or symbol in _defined(ROOT / path), reference
