"""The experiment charter: one JSON file that freezes a study before any result exists.

A charter states the hypothesis, the comparison, the data and its rights, the exact code, the
budget and the decision rules. ``preflight`` turns each unmet requirement into one action. The
charter grants nothing: training bytes still need their live RES-416 grant and GPU use still needs
the owner's authorization for the charter's digest.
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from projects.harness import decision, stats
from projects.harness.ledger import canonical, sha256

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "DYNAMISLM-CHARTER-1"
_DIGEST = re.compile(r"[0-9a-f]{64}")
_REVISION = re.compile(r"[0-9a-f]{40}")
# Every field is required. ``None`` is allowed only where a study can truly lack the item.
_FIELDS: dict[str, type | tuple[type, ...]] = {
    "schema": str,
    "id": str,
    "mission": str,
    "track": str,
    "purpose": str,
    "hypothesis": str,
    "if_unfavourable": str,
    "arms": list,
    "conditions": list,
    "controls": list,
    "foundation": dict,
    "data": list,
    "generation": dict,
    "training": (dict, type(None)),
    "analysis": dict,
    "budget": dict,
    "stages": list,
    "controllers": list,
    "decisions": list,
    "bindings": dict,
    "authorization": dict,
}
PURPOSES = ("ENGINEERING_QUALIFICATION", "DEVELOPMENT", "CONFIRMATORY")
DATA_ROLES = ("train", "validation", "screen", "test", "exposed_benchmark", "calibration")
# Rows in these roles inform training or selection, so they may not share a lineage with others.
FITTED_ROLES = frozenset({"train", "validation", "screen", "calibration"})
# Kept back from every billed allocation for start-up, the last transfer and teardown.
STARTUP_SECONDS = 420.0
RELEASE_SECONDS = 180.0


class CharterError(ValueError):
    """The charter is malformed or differs from what it freezes."""


@dataclass(frozen=True, slots=True)
class Blocker:
    code: str
    problem: str
    action: str


@dataclass(frozen=True, slots=True)
class Charter:
    body: Mapping[str, Any]
    raw: bytes

    @property
    def digest(self) -> str:
        return sha256(self.raw)

    def __getitem__(self, key: str) -> Any:
        return self.body[key]

    def stage(self, name: str) -> Mapping[str, Any]:
        for stage in self.body["stages"]:
            if stage["name"] == name:
                return dict(stage)
        raise CharterError(f"unknown stage {name!r}")


def _need(condition: bool, message: str) -> None:
    if not condition:
        raise CharterError(message)


def _number(value: Any, minimum: float = 0.0) -> bool:
    return type(value) in (int, float) and value >= minimum


def load(raw: bytes, expected: str | None = None) -> Charter:
    """Parse canonical charter bytes. ``expected`` is the digest that was reviewed."""
    try:
        body = json.loads(raw)
    except ValueError as error:
        raise CharterError(f"the charter is not JSON: {error}") from None
    _need(isinstance(body, dict) and canonical(body) == raw, "the charter bytes are not canonical")
    _need(
        expected is None or sha256(raw) == expected, "the charter differs from the reviewed digest"
    )
    _need(set(body) == set(_FIELDS), f"charter fields differ: {sorted(set(body) ^ set(_FIELDS))}")
    for name, kind in _FIELDS.items():
        _need(isinstance(body[name], kind), f"{name} has the wrong type")
    _need(body["schema"] == SCHEMA, "unknown charter schema")
    _need(body["purpose"] in PURPOSES, f"purpose must be one of {PURPOSES}")
    for name in ("id", "mission", "track", "hypothesis", "if_unfavourable"):
        _need(bool(body[name].strip()), f"{name} must say something")
    _need(
        len(body["arms"]) >= 2 and len(set(body["arms"])) == len(body["arms"]),
        "a comparison needs at least two distinct arms",
    )
    _need(bool(body["controls"]), "name at least one control")
    _check_foundation(body["foundation"])
    _check_data(body["data"])
    _check_analysis(body["analysis"])
    _check_budget(body["budget"], body["stages"])
    try:
        decision.check_rules(body["decisions"], set(body["analysis"]["metrics"]))
    except ValueError as error:
        raise CharterError(str(error)) from None
    _need(
        all(isinstance(v, str) and _DIGEST.fullmatch(v) for v in body["bindings"].values()),
        "bindings must map repository paths to SHA-256 digests",
    )
    _need(bool(body["bindings"]), "bind the code that will run")
    _need(
        bool(body["controllers"]) and all(isinstance(m, str) for m in body["controllers"]),
        "name the modules that gate, score and decide",
    )
    return Charter(body, raw)


def _check_foundation(foundation: Mapping[str, Any]) -> None:
    _need(set(foundation) == {"model", "revision"}, "foundation needs model and revision")
    _need(
        bool(_REVISION.fullmatch(str(foundation["revision"]))),
        "pin the foundation to a full 40-character commit",
    )


def _check_data(data: Iterable[Any]) -> None:
    seen: set[str] = set()
    lineages: dict[str, set[str]] = {}
    for entry in data:
        _need(
            isinstance(entry, dict)
            and set(entry) == {"name", "sha256", "role", "rights", "lineages"},
            "each dataset needs name, sha256, role, rights and lineages",
        )
        name = str(entry["name"])
        _need(name not in seen, f"dataset {name} is listed twice")
        seen.add(name)
        _need(bool(_DIGEST.fullmatch(str(entry["sha256"]))), f"{name}: bad digest")
        _need(entry["role"] in DATA_ROLES, f"{name}: role must be one of {DATA_ROLES}")
        _need(bool(str(entry["rights"]).strip()), f"{name}: state the rights basis")
        _need(
            isinstance(entry["lineages"], list) and bool(entry["lineages"]),
            f"{name}: list its source lineages",
        )
        for lineage in entry["lineages"]:
            lineages.setdefault(str(lineage), set()).add(entry["role"])
    for lineage, roles in sorted(lineages.items()):
        _need(
            len(roles) == 1 or not roles & FITTED_ROLES,
            f"contaminated split: lineage {lineage} is in {sorted(roles)}",
        )


def _check_analysis(analysis: Mapping[str, Any]) -> None:
    _need(
        set(analysis)
        == {"cluster", "metrics", "primary", "draws", "seed", "minimum_clusters", "margin"},
        "analysis needs cluster, metrics, primary, draws, seed, minimum_clusters and margin",
    )
    _need(bool(str(analysis["cluster"]).strip()), "name the independent unit")
    _need(analysis["primary"] in analysis["metrics"], "the primary metric must be registered")
    _need(type(analysis["draws"]) is int and analysis["draws"] >= 1000, "use at least 1000 draws")
    _need(type(analysis["seed"]) is int, "the analysis seed must be an integer")
    _need(
        type(analysis["minimum_clusters"]) is int
        and analysis["minimum_clusters"] >= stats.MINIMUM_CLUSTERS,
        f"an interval needs at least {stats.MINIMUM_CLUSTERS} independent clusters",
    )
    _need(_number(analysis["margin"]), "margin must be a nonnegative number")


def _check_budget(budget: Mapping[str, Any], stages: list[Any]) -> None:
    _need(
        set(budget) == {"units", "seconds", "allocations", "max_rate", "purchase"},
        "budget needs units, seconds, allocations, max_rate and purchase",
    )
    _need(budget["purchase"] is False, "a charter cannot authorize a purchase")
    _need(
        all(_number(budget[k]) for k in ("units", "seconds", "max_rate")), "budget must be numeric"
    )
    _need(type(budget["allocations"]) is int and budget["allocations"] >= 1, "allocations >= 1")
    _need(bool(stages), "a charter needs at least one stage")
    names = []
    for stage in stages:
        _need(
            isinstance(stage, dict)
            and set(stage) - {"optional"}
            == {"name", "module", "outputs", "seconds", "attempts", "uses", "gated"},
            "each stage needs name, module, outputs, seconds, attempts, uses and gated",
        )
        # An optional stage names its group. A gate can release it, and a failure in a group
        # releases the rest of that group instead of ending the study.
        group = stage.get("optional", "none")
        _need(isinstance(group, str) and bool(group.strip()), "optional must name a group")
        names.append(stage["name"])
        _need(bool(stage["outputs"]), f"{stage['name']}: name the outputs that prove it ran")
        _need(_number(stage["seconds"], 1), f"{stage['name']}: seconds must be positive")
        _need(type(stage["attempts"]) is int and stage["attempts"] >= 1, "attempts >= 1")
        _need(type(stage["gated"]) is bool, f"{stage['name']}: gated must be true or false")
        _need(set(stage["uses"]) <= {"gpu", "training"}, "uses may name only gpu and training")
    _need(len(set(names)) == len(names), "stage names must be distinct")
    _need("optional" not in stages[0], "the first stage has no gate that could skip it")


@lru_cache(maxsize=4096)
def _imported(source: bytes) -> tuple[tuple[int, str, tuple[str, ...]], ...]:
    """(relative level, module, imported names) of each import. Cached by content, not by path."""
    found: list[tuple[int, str, tuple[str, ...]]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [(0, alias.name, ()) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            found.append((node.level, node.module or "", tuple(a.name for a in node.names)))
        elif (
            # ``import_module("projects.x")`` with a literal name is an import too.
            isinstance(node, ast.Call)
            and getattr(node.func, "id", getattr(node.func, "attr", "")) == "import_module"
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            found.append((0, str(node.args[0].value), ()))
    return tuple(found)


def imports(entry: str, root: Path = ROOT) -> list[str]:
    """Repository files a module can execute: itself and everything it imports, transitively.

    Binding this set, and not a hand-written list, means that a change to executed code always
    invalidates the charter and a change to a report or an unrelated helper never does.
    """
    known: dict[str, list[Path]] = {}

    def find(module: str) -> list[Path]:
        if module not in known:
            known[module] = _locate(module, root)
        return known[module]

    queue = list(find(entry))
    if not queue:
        raise CharterError(f"{entry} is not a repository module")
    seen: set[Path] = set()
    while queue:
        path = queue.pop()
        if path in seen:
            continue
        seen.add(path)
        base = root / "src" if path.is_relative_to(root / "src") else root
        package = path.relative_to(base).parent.parts
        for level, module, names in _imported(path.read_bytes()):
            up = package[: len(package) - level + 1] if level else ()
            prefix = ".".join(p for p in (*up, module) if p)
            for name in (prefix, *(f"{prefix}.{n}" for n in names)):
                queue += [p for p in find(name) if p not in seen]
    return sorted(p.relative_to(root).as_posix() for p in seen)


def _locate(module: str, root: Path) -> list[Path]:
    """The file of a module and the ``__init__`` files that run before it."""
    parts = module.split(".")
    for base in (root, root / "src"):
        path = base.joinpath(*parts)
        for target in (path.with_suffix(".py"), path / "__init__.py"):
            if target.is_file():
                above = (base.joinpath(*parts[:i], "__init__.py") for i in range(1, len(parts)))
                return [*(p for p in above if p.is_file()), target]
    return []


def bind(modules: Iterable[str], files: Iterable[str] = (), root: Path = ROOT) -> dict[str, str]:
    """Digests of every imported source and of each named input file.

    Imports by a computed name cannot be seen in the source. Name such files in ``files``.
    """
    paths = {*files, *(p for module in modules for p in imports(module, root))}
    return {p: sha256((root / p).read_bytes()) for p in sorted(paths)}


def reserve(charter: Charter) -> float:
    """Seconds a billed allocation needs beyond its stages."""
    return STARTUP_SECONDS + RELEASE_SECONDS if charter["budget"]["max_rate"] else 0.0


def changed_files(charter: Charter, root: Path = ROOT) -> list[Blocker]:
    """Bound files that are missing or differ. A result is computed only when there are none."""
    found = []
    for path, expected in sorted(charter["bindings"].items()):
        target = root / path
        if not target.is_file():
            found.append(Blocker("BOUND_FILE_MISSING", path, "restore it or issue a new charter"))
        elif sha256(target.read_bytes()) != expected:
            found.append(
                Blocker("BOUND_FILE_CHANGED", path, "review the change and issue a new charter")
            )
    return found


def _gpu_authorized(charter: Charter) -> bool:
    """The owner's words together with the envelope they cover."""
    grant, budget = charter["authorization"].get("gpu"), charter["budget"]
    return (
        isinstance(grant, dict)
        and set(grant) == {"quote", "units", "seconds", "allocations"}
        and bool(str(grant["quote"]).strip())
        and all(
            _number(grant[k]) and budget[k] <= grant[k] for k in ("units", "seconds", "allocations")
        )
    )


def preflight(
    charter: Charter, root: Path = ROOT, spent: Mapping[str, float] | None = None
) -> list[Blocker]:
    """Everything that still blocks a run, each with the one action that clears it."""
    found = changed_files(charter, root)
    modules = [*(s["module"] for s in charter["stages"]), *charter["controllers"]]
    for module in dict.fromkeys(modules):
        try:
            unbound = set(imports(module, root)) - set(charter["bindings"])
        except CharterError as error:
            found.append(Blocker("UNKNOWN_MODULE", str(error), "fix the module name"))
            continue
        for path in sorted(unbound):
            found.append(Blocker("UNBOUND_CODE", f"{module} imports {path}", "bind it with bind()"))
    uses = {use for stage in charter["stages"] for use in stage["uses"]}
    if ("gpu" in uses or charter["budget"]["max_rate"]) and not _gpu_authorized(charter):
        found.append(
            Blocker(
                "GPU_NOT_AUTHORIZED",
                "this charter can spend compute units",
                "ask the owner to authorize this budget, then record the quote and its limits in "
                "authorization.gpu",
            )
        )
    if "training" in uses:
        if charter["training"] is None:
            found.append(Blocker("NO_RECIPE", "a stage trains", "freeze the training recipe"))
        if not _DIGEST.fullmatch(str(charter["authorization"].get("training_grant") or "")):
            found.append(
                Blocker(
                    "NO_TRAINING_GRANT",
                    "a stage trains on admitted bytes",
                    "obtain the reviewed RES-416 grant for the exact bytes and record its SHA-256; "
                    "admission is checked again at dispatch",
                )
            )
    used = dict(spent or {"allocations": 0, "seconds": 0.0, "units": 0.0})
    budget = charter["budget"]
    needed = sum(stage["seconds"] for stage in charter["stages"]) + reserve(charter)
    if needed > budget["seconds"] - used["seconds"]:
        found.append(
            Blocker(
                "TIME_BUDGET",
                f"stages and teardown need {needed:.0f} s, "
                f"{budget['seconds'] - used['seconds']:.0f} s remain",
                "shorten a stage or ask for a larger envelope",
            )
        )
    if needed * budget["max_rate"] / 3600 > budget["units"] - used["units"] + 1e-9:
        found.append(
            Blocker(
                "UNIT_BUDGET",
                f"stages can cost {needed * budget['max_rate'] / 3600:.2f} units",
                "shorten a stage or ask for a larger envelope",
            )
        )
    return found
