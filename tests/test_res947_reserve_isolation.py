"""RES-947 custodian reserve isolation tool.

These tests use only arbitrary fixed test seeds with the public generator. They never read
a real seed file or reserve bundle, and they never print generated reserve material: every
assertion on reserve-derived data compares booleans computed beforehand.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import warnings
from collections.abc import Iterator
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from projects.reason import reserve_isolation as tool
from projects.reason.contracts import Expression, Input, Operator, Quantity
from projects.reason.environments import Scenario, _calculation
from projects.reason.pilot_curriculum import PILOT_VERSION, family_cases, pilot_families
from projects.reason.supervision import VERSION as C04_CORPUS
from projects.reason.supervision_structures import VERSION as C04_STRUCTURES
from projects.reason.supervision_structures import qualification_cases

from dynamislm.measurement.cmj.registry import METERS_PER_SECOND

REPOSITORY = Path(__file__).resolve().parents[1]
SEED = 4242
KEY = "0f" * 32
SENTINEL = "SENTINEL-reserve-text-7f3a"
TOP_KEYS = {
    "schema",
    "result",
    "failure_code",
    "checks",
    "independent_custody",
    "identifiers",
    "reserve_commitment",
}
IDENTIFIER_KEYS = {
    "repository_commit",
    "pilot_curriculum_version",
    "pilot_registry_digest",
    "pilot_development_registry_digest",
    "c04_corpus_version",
    "tool_source_sha256",
}


def _private(path: Path, text: str, mode: int = 0o600) -> Path:
    path.write_text(text)
    path.chmod(mode)
    return path


@pytest.fixture
def custody(tmp_path: Path) -> tuple[Path, Path]:
    return _private(tmp_path / "seed", f"{SEED}\n"), _private(tmp_path / "key", KEY + "\n")


def _run(capfd: pytest.CaptureFixture[str], *argv: str) -> tuple[int, dict[str, Any], str]:
    code = tool.main(list(argv))
    out, err = capfd.readouterr()
    lines = out.splitlines()
    assert len(lines) == 1
    return code, json.loads(lines[0]), out + err


def _family(name: str) -> tuple[Any, ...]:
    spec = next(item for item in pilot_families() if item.name == name)
    return family_cases(spec)


def _checks(reserve: tuple[Any, ...]) -> dict[str, bool]:
    ctx = tool.Context(reserve, SEED)
    out = {}
    for name, function in tool.CHECK_FUNCTIONS.items():
        try:
            out[name] = function(ctx)
        except Exception:
            out[name] = False
    return out


# --- Custody ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("inside", "custody-seed-inside-repository"),
        ("mode", "custody-seed-not-private"),
        ("group-read", "custody-seed-not-private"),
        ("symlink", "custody-seed-not-regular-file"),
        ("missing", "custody-seed-not-regular-file"),
        ("directory", "custody-seed-not-regular-file"),
        ("text", "custody-seed-invalid"),
        ("negative", "custody-seed-invalid"),
        ("plus", "custody-seed-invalid"),
        ("range", "custody-seed-invalid"),
        ("huge", "custody-seed-invalid"),
        ("empty", "custody-seed-invalid"),
    ],
)
def test_seed_custody_violations_fail_with_fixed_codes(
    tmp_path: Path, capfd: pytest.CaptureFixture[str], label: str, expected: str
) -> None:
    key = _private(tmp_path / "key", KEY)
    seed = tmp_path / "seed"
    if label == "inside":
        (tmp_path / "repo" / ".git").mkdir(parents=True)
        seed = _private(tmp_path / "repo" / "seed", str(SEED))
    elif label == "mode":
        _private(seed, str(SEED), 0o644)
    elif label == "group-read":
        _private(seed, str(SEED), 0o640)
    elif label == "symlink":
        target = _private(tmp_path / "target", str(SEED))
        seed.symlink_to(target)
    elif label == "directory":
        seed.mkdir(mode=0o700)
    elif label != "missing":
        text = {
            "text": "seed",
            "negative": "-5",
            "plus": "+5",
            "range": str(2**64),
            "huge": "9" * 200,
            "empty": "",
        }[label]
        _private(seed, text)
    code, evidence, everything = _run(
        capfd, "--qualification-seed-file", str(seed), "--commitment-key-file", str(key)
    )
    assert code == 1
    assert evidence["result"] == "FAIL"
    assert evidence["failure_code"] == expected
    assert evidence["checks"]["custody_valid"] is False
    assert evidence["reserve_commitment"] is None
    assert evidence["independent_custody"] is False
    assert all(
        evidence["checks"][name] is None
        for name in tool.CHECKS
        if name not in {"custody_valid", "clean_checkout"}
    )
    assert str(tmp_path) not in everything


def test_repository_worktree_and_key_custody(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    seed = _private(tmp_path / "seed", str(SEED))
    for text, mode, expected in (
        ("short", 0o600, "custody-key-invalid"),
        ("0F" * 32, 0o600, "custody-key-invalid"),
        (KEY, 0o644, "custody-key-not-private"),
    ):
        key = _private(tmp_path / "key", text, mode)
        _, evidence, _ = _run(
            capfd, "--qualification-seed-file", str(seed), "--commitment-key-file", str(key)
        )
        assert evidence["failure_code"] == expected
    # A file inside this repository's worktree is rejected even when private.
    inside = REPOSITORY / ".pytest-reserve-isolation-seed"
    try:
        _private(inside, str(SEED))
        key = _private(tmp_path / "key", KEY)
        _, evidence, _ = _run(
            capfd, "--qualification-seed-file", str(inside), "--commitment-key-file", str(key)
        )
        assert evidence["failure_code"] == "custody-seed-inside-repository"
    finally:
        inside.unlink(missing_ok=True)


def test_usage_errors_emit_one_fixed_object(capfd: pytest.CaptureFixture[str]) -> None:
    for argv in ((), ("--bogus", SENTINEL), ("--qualification-seed-file",)):
        code, evidence, everything = _run(capfd, *argv)
        assert code == 1
        assert evidence["failure_code"] == "usage"
        assert SENTINEL not in everything


# --- Output schema and suppression ------------------------------------------------------------


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def test_output_schema_is_an_exact_allow_list(
    custody: tuple[Path, Path], capfd: pytest.CaptureFixture[str]
) -> None:
    seed, key = custody
    code, evidence, everything = _run(
        capfd, "--qualification-seed-file", str(seed), "--commitment-key-file", str(key)
    )
    assert set(evidence) == TOP_KEYS
    assert tuple(evidence["checks"]) == tuple(sorted(tool.CHECKS))
    assert set(evidence["identifiers"]) == IDENTIFIER_KEYS
    assert evidence["schema"] == tool.SCHEMA
    assert evidence["independent_custody"] is False
    assert evidence["failure_code"] is None
    assert all(type(value) is bool for value in evidence["checks"].values())
    assert code == (0 if evidence["result"] == "PASS" else 1)
    identifiers = evidence["identifiers"]
    assert identifiers["pilot_curriculum_version"] == PILOT_VERSION
    assert identifiers["c04_corpus_version"] == C04_CORPUS
    allowed = {
        tool.SCHEMA,
        "PASS",
        "FAIL",
        PILOT_VERSION,
        C04_CORPUS,
        *TOP_KEYS,
        *IDENTIFIER_KEYS,
        *tool.CHECKS,
    }
    patterns = (
        r"[0-9a-f]{40}",
        r"[0-9a-f]{64}",
        r"sha256:[0-9a-f]{64}",
        r"hmac-sha256:[0-9a-f]{64}",
    )
    for text in _strings(evidence):
        ok = text in allowed or any(re.fullmatch(item, text) for item in patterns)
        assert ok
    # Exactly one canonical line, no other output at all.
    assert everything == tool.canonical(evidence) + "\n"


def test_exception_text_never_reaches_stdout_or_stderr(
    custody: tuple[Path, Path],
    capfd: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed, key = custody

    def noisy(_: object) -> bool:
        print(SENTINEL)
        print(SENTINEL, file=sys.stderr)
        warnings.warn(SENTINEL, stacklevel=1)
        raise ValueError(SENTINEL)

    monkeypatch.setitem(tool.CHECK_FUNCTIONS, "joint_isolation", noisy)
    code, evidence, everything = _run(
        capfd, "--qualification-seed-file", str(seed), "--commitment-key-file", str(key)
    )
    assert SENTINEL not in everything
    assert code == 1
    assert evidence["result"] == "FAIL"
    assert evidence["failure_code"] == "check-error"
    assert evidence["checks"]["joint_isolation"] is None

    def not_bool(_: object) -> object:
        return SENTINEL

    monkeypatch.setitem(tool.CHECK_FUNCTIONS, "joint_isolation", not_bool)
    _, evidence, everything = _run(
        capfd, "--qualification-seed-file", str(seed), "--commitment-key-file", str(key)
    )
    assert SENTINEL not in everything
    assert evidence["failure_code"] == "check-error"

    def broken(_: int) -> tuple[Any, ...]:
        print(SENTINEL)
        raise KeyError(SENTINEL)

    monkeypatch.setattr(tool, "generate_reserve", broken)
    code, evidence, everything = _run(
        capfd, "--qualification-seed-file", str(seed), "--commitment-key-file", str(key)
    )
    assert SENTINEL not in everything
    assert code == 1
    assert evidence["failure_code"] == "generation-error"
    assert evidence["reserve_commitment"] is None
    assert all(evidence["checks"][name] is None for name in tool.CHECK_FUNCTIONS)


# --- Mutants that must fail -------------------------------------------------------------------


def _copy(case: Any, suffix: str, *, question: str | None = None) -> Any:
    scenario = Scenario(
        f"mutant-family-{suffix}",
        f"mutant-archetype-{suffix}",
        f"mutant-cluster-{suffix}",
        None,
        SEED,
        C04_STRUCTURES,
    )
    task = replace(
        case.task,
        id=f"synthetic-c04-mutant-{suffix}",
        question=question or case.task.question,
    )
    return replace(case, scenario=scenario, task=task)


def _rename_inputs(case: Any, mapping: dict[str, str]) -> Any:
    def term(value: object) -> object:
        if isinstance(value, str):
            return mapping.get(value, value)
        assert isinstance(value, Expression)
        return Expression(value.operator, tuple(term(item) for item in value.operands))  # type: ignore[misc]

    inputs = tuple(replace(item, id=mapping.get(item.id, item.id)) for item in case.task.inputs)
    solutions = tuple(
        replace(
            solution,
            steps=tuple(
                replace(
                    step,
                    input_ids=tuple(mapping.get(item, item) for item in step.input_ids),
                    expression=None if step.expression is None else term(step.expression),
                )
                for step in solution.steps
            ),
        )
        for solution in case.worked_solutions
    )
    return replace(case, task=replace(case.task, inputs=inputs), worked_solutions=solutions)


SHAPE_CHECKS = (
    "shape_c04_disjoint",
    "shape_canonical_disjoint",
    "subtree_disjoint",
    "canonical_step_disjoint",
)


def test_real_test_seed_passes_every_check() -> None:
    outcome = _checks(qualification_cases(SEED))
    failed = sorted(name for name, value in outcome.items() if value is not True)
    assert failed == []


def test_injected_pilot_case_fails() -> None:
    pilot = _family(tool.NN1_FAMILY)[0]
    outcome = _checks((*qualification_cases(SEED), pilot))
    for name in (
        "reserve_verified",
        "joint_isolation",
        "reserved_names_disjoint",
        "numerical_givens_disjoint",
        "numerical_answers_disjoint",
        "nn1_three_phase_full_shape_disjoint",
        "nn1_three_phase_subtree_disjoint",
        *SHAPE_CHECKS,
    ):
        assert outcome[name] is False, name


def test_renamed_copy_fails() -> None:
    pilot = _family(tool.NN2_FAMILY)[0]
    mutant = _copy(pilot, "renamed", question="A reworded jump question about apex timing.")
    outcome = _checks((*qualification_cases(SEED), mutant))
    for name in (
        "joint_isolation",
        "numerical_givens_disjoint",
        "numerical_answers_disjoint",
        "nn2_apex_full_shape_disjoint",
        "nn2_apex_subtree_disjoint",
        *SHAPE_CHECKS,
    ):
        assert outcome[name] is False, name


def test_shared_shape_with_renamed_inputs_and_new_numbers_fails() -> None:
    pilot = _family(tool.NN1_FAMILY)[0]
    mapping = {item.id: f"renamed-{index}" for index, item in enumerate(pilot.task.inputs)}
    mutant = _rename_inputs(_copy(pilot, "shape", question="Reworded phase question."), mapping)
    inputs = tuple(
        replace(item, value=replace(item.value, magnitude=item.value.magnitude + 1))
        if isinstance(item.value, Quantity) and item.id == mapping["mass"]
        else item
        for item in mutant.task.inputs
    )
    mutant = replace(mutant, task=replace(mutant.task, inputs=inputs))
    outcome = _checks((*qualification_cases(SEED), mutant))
    # Name-bearing C04 shapes miss the renamed copy; the canonical checks catch it.
    assert outcome["shape_c04_disjoint"] is True
    for name in (
        "shape_canonical_disjoint",
        "subtree_disjoint",
        "canonical_step_disjoint",
        "nn1_three_phase_full_shape_disjoint",
        "nn1_three_phase_subtree_disjoint",
    ):
        assert outcome[name] is False, name


def test_reserved_name_reuse_fails() -> None:
    reserve = qualification_cases(SEED)
    pilot_cluster = _family(tool.NN1_FAMILY)[0].scenario.cluster
    renamed = replace(reserve[0], scenario=replace(reserve[0].scenario, cluster=pilot_cluster))
    outcome = _checks((renamed, *reserve[1:]))
    assert outcome["reserved_names_disjoint"] is False
    assert outcome["joint_isolation"] is False
    # A reserve family the pilot deny list does not name also fails closed.
    stale = replace(reserve[0], scenario=replace(reserve[0].scenario, family="unlisted-family"))
    assert _checks((stale, *reserve[1:]))["reserved_names_disjoint"] is False


def test_identical_or_contained_givens_and_identical_answers_fail() -> None:
    reserve = qualification_cases(SEED)
    pilot = _family(tool.NN3_FAMILY)[0]
    same = replace(reserve[0], task=replace(reserve[0].task, inputs=pilot.task.inputs))
    assert _checks((same, *reserve[1:]))["numerical_givens_disjoint"] is False
    extra = Input("extra", Quantity(1, METERS_PER_SECOND))
    superset = replace(
        reserve[0], task=replace(reserve[0].task, inputs=(*pilot.task.inputs, extra))
    )
    assert _checks((superset, *reserve[1:]))["numerical_givens_disjoint"] is False
    answers = replace(reserve[0], reference=pilot.reference)
    assert _checks((answers, *reserve[1:]))["numerical_answers_disjoint"] is False


def test_empty_or_foreign_reserve_fails() -> None:
    assert _checks(())["reserve_verified"] is False
    reserve = qualification_cases(SEED)
    other = qualification_cases(SEED + 1)
    assert _checks((*reserve[:1], other[1]))["reserve_verified"] is False


# --- Near-neighbour definitions catch reserve-equivalent items --------------------------------


def _with_family(name: str, cases: tuple[Any, ...]) -> tool.Context:
    ctx = tool.Context(qualification_cases(SEED), SEED)
    ctx.family_cases[name] = cases
    return ctx


def _decomposed(case: Any) -> Any:
    """The same computation as a signed initial momentum item, split into two steps with
    commuted operands and renamed inputs."""
    velocity = ["in", METERS_PER_SECOND.identifier.stable_id]
    target = None
    for solution in case.worked_solutions:
        for step in solution.steps:
            if isinstance(step.expression, Expression) and tool.adds_velocity_increment(
                tool._walk(tool.canonical_steps(case, solution)[step.id][1]), velocity[1]
            ):
                target = (solution, step)
    assert target is not None
    solution, step = target
    assert isinstance(step.expression, Expression)
    first, second = step.expression.operands
    increment = _calculation("increment", step.result, second, step.input_ids)
    combined = replace(
        step,
        expression=Expression(Operator.ADD, ("increment", first)),
        dependencies=("increment",),
    )
    steps = tuple(
        item
        for other in solution.steps
        for item in ((increment, combined) if other == step else (other,))
    )
    return replace(case, worked_solutions=(replace(solution, steps=steps),))


def test_canonical_steps_see_through_decomposition_and_renaming() -> None:
    reserve = qualification_cases(SEED)
    mutated = [_decomposed(case) for case in reserve if _signed_initial_velocity(case)]
    has_one = len(mutated) == 1
    assert has_one
    renamed = _rename_inputs(mutated[0], {"initial": "start", "impulse": "push", "mass": "body"})
    subtree_same = tool._subtree_shapes_disjoint((renamed,), reserve)
    canonical_same = tool._canonical_steps_disjoint((renamed,), reserve)
    assert subtree_same is True  # step-split hides it from positional subtrees
    assert canonical_same is False  # inlining and commutation recover it
    shape_same = tool._full_shape_disjoint((renamed,), reserve)
    assert shape_same is False


def _has_increment(case: Any) -> bool:
    velocity = METERS_PER_SECOND.identifier.stable_id
    return any(
        tool.adds_velocity_increment(tool._walk(item[1]), velocity)
        for solution in case.worked_solutions
        for item in tool.canonical_steps(case, solution).values()
    )


def _signed_initial_velocity(case: Any) -> bool:
    """The reserve's signed-nonzero-initial-momentum item (its public deny-listed name)."""
    return case.scenario.archetype == "signed-nonzero-initial-momentum" and _has_increment(case)


def test_composite_containment_is_detected() -> None:
    a, b, c = ["in", "a"], ["in", "b"], ["in", "c"]
    pattern = ["add", a, ["divide", b, c]]
    assert tool._contains(["square", ["add", a, ["divide", b, c], ["in", "d"]]], pattern)
    assert not tool._contains(["add", a, ["divide", c, b]], pattern)
    assert tool._operators(pattern) == 2
    assert tool._operators(["add", a, b, c]) == 2


def test_nn1_rejects_reserve_equivalent_members_and_exposed_intermediates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reserve = qualification_cases(SEED)
    for member in reserve:
        ctx = _with_family(tool.NN1_FAMILY, (member,))
        verdict = tool.check_nn1_from_rest(ctx)
        assert verdict is False
        assert tool.CHECK_FUNCTIONS["nn1_three_phase_full_shape_disjoint"](ctx) is False
    real = _family(tool.NN1_FAMILY)
    has_increment = any(_has_increment(case) for case in real)
    assert has_increment is False
    case = real[0]
    values = [
        Fraction(str(item.value.magnitude))
        for item in case.task.inputs
        if isinstance(item.value, Quantity) and item.id in {"unweighting", "mass"}
    ]
    intermediate = values[0] / values[1]
    assert intermediate < 0
    original = tool.rendered_texts
    for leaked in (
        float(intermediate),
        f"velocity after unweighting {float(-intermediate):.3f} m/s",
    ):

        def rendered(item: Any, leaked: object = leaked) -> Iterator[object]:
            yield from original(item)
            if item is case:
                yield {"note": leaked}

        monkeypatch.setattr(tool, "rendered_texts", rendered)
        assert tool.check_nn1_from_rest(_with_family(tool.NN1_FAMILY, real)) is False
    monkeypatch.setattr(tool, "rendered_texts", original)
    assert tool.check_nn1_from_rest(_with_family(tool.NN1_FAMILY, real)) is True


def test_nn2_rejects_momentum_and_velocity_updates() -> None:
    reserve = qualification_cases(SEED)
    for member in (*reserve, *_family(tool.NN1_FAMILY)[:1]):
        assert tool.check_nn2_apex(_with_family(tool.NN2_FAMILY, (member,))) is False
    decomposed = _decomposed(next(case for case in reserve if _signed_initial_velocity(case)))
    assert tool.check_nn2_apex(_with_family(tool.NN2_FAMILY, (decomposed,))) is False
    assert tool.check_nn2_apex(_with_family(tool.NN2_FAMILY, _family(tool.NN2_FAMILY)))


def test_nn3_least_impulse_exposure_is_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    from projects.reason.pilot_families.d1_impulse import _least_impulse

    for threshold in (Fraction(24, 100), Fraction(3, 10), Fraction(36, 100)):
        for mass in (60, 75, 90):
            least = tool.least_required_impulse(threshold, Fraction(mass), Fraction("9.81"))
            brute = next(
                n for n in range(1, 10_000) if n * n >= 2 * Fraction("9.81") * threshold * mass**2
            )
            assert least == brute == _least_impulse(threshold, mass)
    cases = _family(tool.NN3_FAMILY)
    case = cases[0]
    values = {
        item.id: Fraction(str(item.value.magnitude))
        for item in case.task.inputs
        if isinstance(item.value, Quantity)
    }
    least = tool.least_required_impulse(values["threshold"], values["mass"], values["gravity"])
    net = sum(
        (
            value
            for key, value in values.items()
            if key not in {"mass", "threshold", "gravity", "two"}
        ),
        Fraction(0),
    )
    original = tool.rendered_texts
    for leaked in (
        least,
        f"least impulse {least} N·s",
        f"needs {float(least / values['mass']):.3f} m/s",
        float(least / values["mass"]),
        f"short by {least - net} N·s",
    ):

        def rendered(item: Any, leaked: object = leaked) -> Iterator[object]:
            yield from original(item)
            if item is case:
                yield [leaked]

        monkeypatch.setattr(tool, "rendered_texts", rendered)
        assert tool.check_nn3_least_impulse(_with_family(tool.NN3_FAMILY, cases)) is False
    monkeypatch.setattr(tool, "rendered_texts", original)
    assert tool.check_nn3_least_impulse(_with_family(tool.NN3_FAMILY, cases)) is True
    # A digest or identifier that merely contains the digits is not a numeric literal.
    assert not tool.exposes([f"sha256:ab{least}cd", f"c{least}"], [Fraction(least)])


def test_missing_named_family_fails_closed() -> None:
    ctx = tool.Context(qualification_cases(SEED), SEED)
    del ctx.family_cases[tool.NN3_FAMILY]
    with pytest.raises(LookupError):
        tool.check_nn3_least_impulse(ctx)


# --- Determinism, commitment and the subprocess PASS run --------------------------------------


def test_determinism_and_keyed_commitment(tmp_path: Path) -> None:
    seed = _private(tmp_path / "seed", str(SEED))
    key = _private(tmp_path / "key", KEY)
    first = tool.evaluate(seed, key)
    assert tool.canonical(first) == tool.canonical(tool.evaluate(seed, key))
    other_key = _private(tmp_path / "key2", "a1" * 32)
    other_seed = _private(tmp_path / "seed2", str(SEED + 1))
    keyed = tool.evaluate(seed, other_key)["reserve_commitment"]
    reseeded = tool.evaluate(other_seed, key)["reserve_commitment"]
    distinct = len({first["reserve_commitment"], keyed, reseeded}) == 3
    assert distinct
    assert first["identifiers"] == tool.evaluate(other_seed, key)["identifiers"]


def test_cli_subprocess_passes_and_prints_only_the_json(tmp_path: Path) -> None:
    seed = _private(tmp_path / "seed", str(SEED))
    key = _private(tmp_path / "key", KEY)
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "projects.reason",
            "reserve-isolation",
            "--qualification-seed-file",
            str(seed),
            "--commitment-key-file",
            str(key),
        ],
        cwd=REPOSITORY,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    no_stderr = completed.stderr == ""
    assert no_stderr
    lines = completed.stdout.splitlines()
    assert len(lines) == 1
    evidence = json.loads(lines[0])
    assert lines[0] == tool.canonical(evidence)
    assert evidence["independent_custody"] is False
    assert evidence["failure_code"] is None
    failed = sorted(
        name
        for name, value in evidence["checks"].items()
        if value is not True and name != "clean_checkout"
    )
    assert failed == []
    clean = evidence["checks"]["clean_checkout"]
    assert evidence["result"] == ("PASS" if clean else "FAIL")
    assert completed.returncode == (0 if clean else 1)
