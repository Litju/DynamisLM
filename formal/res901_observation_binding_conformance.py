"""Compare the optional Lean checker with the Python V3 renderers and A03 resolver."""

from __future__ import annotations

import importlib
import io
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from projects.action.contracts import a02_v3_contract as v3  # noqa: E402
from projects.action.operations import a1_cases, a1_representation  # noqa: E402
from scripts import a03_scientific_admission as admission  # noqa: E402

fixtures = importlib.import_module("test_longitudinal_statistics")

CHECKER = ROOT / "formal/.lake/build/bin/binding_check"
A1_V2_REV = "c54292f1faf2acd6447208fcc036b327e018afb3"
UNRESOLVED = "V3_OBSERVATION_REFERENCE_UNRESOLVED"
PARSE_ERRORS = {
    "V3_INVALID_REQUEST": "invalid_request",
    "V3_INVALID_PROPOSAL": "invalid_proposal",
    UNRESOLVED: "unresolved",
}


@dataclass(frozen=True)
class Case:
    name: str
    rows: list[Any]
    visible: list[Any]
    refs: object
    bound: admission.BoundRequest | None = None
    direct_resolve: bool = False

    def wire(self) -> dict[str, object]:
        return {"rows": self.rows, "visible": self.visible, "refs": self.refs}


def _v2_content(request: dict[str, Any]) -> str:
    try:
        archive = subprocess.check_output(
            [
                "git",
                "archive",
                A1_V2_REV,
                "scripts",
                "src",
                "experiments/a02/system-action-development-v3.txt",
            ],
            cwd=ROOT,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Fetch pinned A1 v2 source with git fetch origin {A1_V2_REV}") from exc
    with tempfile.TemporaryDirectory(prefix="res901-a1-v2-") as directory:
        with tarfile.open(fileobj=io.BytesIO(archive)) as snapshot:
            snapshot.extractall(directory, filter="data")
        renderer = """\
import json
import sys
sys.path[:0] = [".", "src"]
from scripts import a1_v2
print(a1_v2.render_messages(json.load(sys.stdin), "S-hist")[-1]["content"])
"""
        return subprocess.run(
            [sys.executable, "-I", "-c", renderer],
            cwd=directory,
            input=v3.canonical(request),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.rstrip("\n")


def _request(rows: list[Any]) -> dict[str, Any]:
    return {"question": "SYNTHETIC RES-901", "observations": rows}


def _visible(content: str) -> list[Any]:
    rows: list[Any] = v3.json_object(content)[v3.REQUEST_KEY]["observations"]
    return rows


def _bound(count: int) -> admission.BoundRequest:
    entries = fixtures._entries(
        tuple(float(i) for i in range(count)), prefix=f"synthetic-res901-{count}"
    )
    return admission.BoundRequest(
        "SYNTHETIC RES-901", fixtures._input(entries), (fixtures._record(entries),)
    )


def _action(refs: object) -> str:
    return v3.format_action(
        {
            "analysis_class": v3.NONE,
            "operation": v3.NONE,
            "observation_ids": refs,
            "target_claims": {"measurement": [], "relationship": []},
        }
    )


def cases() -> Iterator[Case]:
    no_source = admission.BoundRequest("SYNTHETIC RES-901 without source", None, ())
    yield Case("no-source-empty", [], [], [], no_source)
    yield Case("no-source-reference", [], [], ["observation-1"], no_source)
    for count in range(2, v3.MAX_OBSERVATIONS + 1):
        bound = _bound(count)
        request = bound.model_request()
        rows = request["observations"]
        visible = _visible(v3.user_message(request))
        ids = v3.observation_ids(request)
        yield Case(f"all-reversed-{count}", rows, visible, ids[::-1], bound)
        yield Case(f"alternating-reversed-{count}", rows, visible, ids[::-2], bound)
        yield Case(f"duplicate-{count}", rows, visible, [ids[0], ids[0]], bound)
        yield Case(f"unknown-{count}", rows, visible, [f"observation-{count + 1}"], bound)

    bound = _bound(4)
    rows = bound.model_request()["observations"]
    visible = _visible(v3.user_message(bound.model_request()))
    refs = ["observation-4", "observation-2"]
    for name, invalid in (
        ("zero", ["observation-0"]),
        ("leading-zero", ["observation-01"]),
        ("wrong-id-type", [1]),
        ("nonlist", "observation-1"),
        ("too-many-refs", [f"observation-{i}" for i in range(1, v3.MAX_OBSERVATIONS + 2)]),
        ("empty-bound", []),
    ):
        yield Case(name, rows, visible, invalid, bound)
    yield Case("unknown-direct-resolve", rows, visible, ["observation-5"], bound, True)
    yield Case("visible-reordered", rows, visible[::-1], refs, bound)
    yield Case("visible-duplicate", rows, [visible[0], visible[0], *visible[2:]], refs, bound)
    yield Case(
        "visible-unknown", rows, [{**visible[0], "id": "observation-99"}, *visible[1:]], refs, bound
    )
    yield Case(
        "visible-changed-payload", rows, [{**visible[0], "value": 42}, *visible[1:]], refs, bound
    )
    for name, projected in (("single", rows[:1]), ("identical-payloads", [rows[0], rows[0]])):
        request = _request(projected)
        yield Case(
            name, projected, _visible(v3.user_message(request)), v3.observation_ids(request)[::-1]
        )
    yield Case("malformed-row", [None], [], [])
    yield Case("too-many-rows", [rows[0]] * (v3.MAX_OBSERVATIONS + 1), [], [])
    yield Case("preassigned-id", [{"id": "observation-1", **rows[0]}], [], [])

    request = a1_representation.operational_request(a1_cases.load_manifest()["cases"][0])
    v1 = _visible(a1_representation.render_messages(request, "S-hist")[-1]["content"])
    v2_content = _v2_content(request)
    if not v1 or any("id" in row for row in v1) or v2_content != v3.user_message(request):
        raise AssertionError("expected the A1 v1 missing IDs and the canonical v2 repair")
    yield Case("a1-v1", request["observations"], v1, [])
    yield Case("a1-v2", request["observations"], _visible(v2_content), [])


def _python_result(case: Case) -> tuple[dict[str, Any], str]:
    request = case.bound.model_request() if case.bound is not None else _request(case.rows)
    try:
        expected = _visible(v3.user_message(request))
    except ValueError:
        return {"inventory": False, "parse": "invalid_request", "selected": None}, "invalid_request"
    inventory = case.visible == expected

    def result(
        status: str, oracle: str, selected: list[int] | None = None
    ) -> tuple[dict[str, Any], str]:
        return {"inventory": inventory, "parse": status, "selected": selected}, oracle

    if case.bound is None:
        ids = v3.observation_ids(request)
        try:
            action = v3.parse_action(
                _action(case.refs),
                v3.observation_ids(_request([{} for _ in range(v3.MAX_OBSERVATIONS)])),
            )
        except ValueError:
            return result("invalid_proposal", "projection_only")
        selected_ids = set(action["observation_ids"])
        if not selected_ids.issubset(ids):
            return result("unresolved", "projection_only")
        return result(
            "ok",
            "projection_only",
            [index for index, alias in enumerate(ids) if alias in selected_ids] or None,
        )

    try:
        if case.direct_resolve:
            assert isinstance(case.refs, list)
            proposal = admission.Proposal(None, tuple(case.refs), None, (), ())
        else:
            proposal = case.bound.parse(_action(case.refs))
    except admission.ProposalError as exc:
        return result(PARSE_ERRORS[exc.code], "parse_rejected")

    try:
        support = case.bound.resolve(proposal)
    except admission.ProposalError as exc:
        if exc.code != UNRESOLVED or (not case.direct_resolve and proposal.observation_ids):
            raise
        return result("unresolved" if case.direct_resolve else "ok", "resolve_rejected")
    indices = {entry.canonical_entry_id: index for index, entry in enumerate(case.bound.entries)}
    selection = [indices[entry.canonical_entry_id] for entry in support.included_entries]
    if support.included_entries != tuple(case.bound.entries[i] for i in selection):
        raise AssertionError("resolver changed the contents of a selected source entry")
    return result("ok", "resolve_success", selection)


def main() -> None:
    samples = list(cases())
    subprocess_result = subprocess.run(
        [str(CHECKER)],
        input="".join(v3.canonical(case.wire()) + "\n" for case in samples),
        capture_output=True,
        text=True,
        check=False,
    )
    if subprocess_result.returncode or subprocess_result.stderr:
        raise SystemExit(f"Lean checker failed: {subprocess_result.stderr}")
    parse_counts: Counter[str] = Counter()
    oracle_counts: Counter[str] = Counter()
    historical = {}
    for case, output in zip(samples, subprocess_result.stdout.splitlines(), strict=True):
        expected, oracle = _python_result(case)
        actual = v3.json_object(output)
        if actual != expected:
            raise AssertionError(f"{case.name}: expected {expected!r}, got {actual!r}")
        parse_counts[expected["parse"]] += 1
        oracle_counts[oracle] += 1
        if case.name.startswith("a1-"):
            historical[case.name] = {
                "rows": len(case.rows),
                "visible_ids": sum("id" in row for row in case.visible),
                "inventory_matches": actual["inventory"],
            }
    print(
        v3.canonical(
            {
                "status": "PASS",
                "cases": len(samples),
                "parse": parse_counts,
                "python_oracle": oracle_counts,
                "historical": historical,
            }
        )
    )


if __name__ == "__main__":
    main()
