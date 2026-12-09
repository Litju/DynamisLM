from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from projects.reason.contracts import Finding, Operator, Quantity
from projects.reason.scientific_policy import op
from projects.reason.supervision import (
    Partition,
    _digest,
    audit_isolation,
    build,
    write_bundle,
)
from projects.reason.supervision_structures import (
    development_cases,
    qualification_cases,
    training_cases,
    verify_case,
)

from dynamislm.measurement.cmj.registry import METER
from dynamislm.serialization import canonical_hash
from dynamislm.training_data.admission import require_admitted

REPOSITORY = Path(__file__).resolve().parents[1]


def _demo_count(text: str) -> int:
    return len(text.encode())


def _demo(seed: int | None = 4242) -> tuple[dict[str, bytes], dict[str, Any]]:
    return build(seed, _demo_count, {"counter": "test UTF-8 bytes"}, REPOSITORY)


def test_determinism_matched_exposure_and_quarantined_reserve() -> None:
    files, report = _demo()
    assert (files, report) == _demo()
    changed, changed_report = _demo(5252)
    for name in files:
        if not name.startswith("qualification/"):
            assert files[name] == changed[name]
    assert changed["qualification/manifest.json"] != files["qualification/manifest.json"]
    assert report["train"] == changed_report["train"]
    assert report["development"] == changed_report["development"]
    public_files, public_report = _demo(None)
    assert "qualification" not in public_report
    assert public_files == {
        key: value for key, value in files.items() if not key.startswith("qualification/")
    }
    assert "case_index" not in report["qualification"]
    assert "token_counts_sorted" not in report["qualification"]
    assert report["qualification"]["independent_custody"] is False
    assert report["qualification"]["human_review"] is False

    qualification = json.loads(files["qualification/manifest.json"])
    assert set(qualification["files"]) == {"tasks.jsonl", "references.jsonl"}
    assert "qualification/worked.jsonl" not in files
    for line in files["qualification/tasks.jsonl"].splitlines():
        assert set(json.loads(line)) == {"key", "prompt"}
    for split, count in (("train", 8), ("development", 2)):
        compact = [json.loads(line) for line in files[f"{split}/answer-only.jsonl"].splitlines()]
        worked = [json.loads(line) for line in files[f"{split}/worked.jsonl"].splitlines()]
        assert len(compact) == len(worked) == count
        manifest = json.loads(files[f"{split}/manifest.json"])
        assert set(manifest["files"]) == {"answer-only.jsonl", "worked.jsonl", "references.jsonl"}
        assert len({row["source_id"] for row in manifest["rights"].values()}) == 3
        for name, digest in manifest["files"].items():
            assert _digest(files[f"{split}/{name}"]) == digest
            assert manifest["rights"][name]["production_training"] == "EVIDENCE_REQUIRED"
        for a, w in zip(compact, worked, strict=True):
            assert a["key"] == w["key"] and a["prompt"] == w["prompt"]
            assert a["target"] == w["target"]["answer"]
            assert "steps" not in a["target"] and w["target"]["steps"]
            prompt = json.dumps(a["prompt"])
            assert all(
                word not in prompt
                for word in (
                    "synthetic-c0",
                    "signed change is not",
                    "case stipulates their comparability",
                    "task_hash",
                    "scenario",
                    "independent exact arithmetic",
                )
            )
            assert "synthetic-c0" not in json.dumps(a["target"])
            assert "synthetic-c0" not in json.dumps(w["target"])
    assert report["shortcut_audit"]["question_only_conflicting_groups"] >= 3
    assert report["shortcut_audit"]["numeric_only_conflicting_groups"] >= 1
    assert report["train"]["verified_derivations"] > report["train"]["problems"]
    with pytest.raises(PermissionError, match="diagnostic only"):
        require_admitted(report, allow_synthetic=True)


def test_leakage_audit_fails_family_structure_cluster_template_and_duplicate() -> None:
    first, other = development_cases()
    assert first.task.question == other.task.question
    for field, message in (
        ("family", "family overlap"),
        ("archetype", "structure overlap"),
        ("cluster", "source cluster overlap"),
    ):
        # A candidate cannot evade the audit by changing the other two IDs and wording.
        overrides = {"family": "new-family", "archetype": "new-structure", "cluster": "new-root"}
        overrides[field] = getattr(first.scenario, field)
        disguised = replace(
            other,
            scenario=replace(
                other.scenario,
                family=overrides["family"],
                archetype=overrides["archetype"],
                cluster=overrides["cluster"],
            ),
            task=replace(other.task, question="A separate surface form."),
        )
        with pytest.raises(ValueError, match=message):
            audit_isolation((Partition("train", (first,)), Partition("development", (disguised,))))
    disguised = replace(
        other, scenario=replace(other.scenario, family="other", archetype="other", cluster="other")
    )
    with pytest.raises(ValueError, match="template overlap"):
        audit_isolation((Partition("train", (first,)), Partition("qualification", (disguised,))))
    duplicate = replace(first, task=replace(first.task, id="new-id", question="Paraphrase only."))
    with pytest.raises(ValueError, match="duplicate visible problem"):
        audit_isolation((Partition("train", (first,)), Partition("development", (duplicate,))))


def test_write_permissions_and_no_git_artifacts(tmp_path: Path) -> None:
    files, report = _demo()
    with pytest.raises(ValueError, match="outside Git"):
        write_bundle(REPOSITORY / ".forbidden-corpus", files, report, REPOSITORY)
    output = tmp_path / "private"
    write_bundle(output, files, report, REPOSITORY)
    assert (output.stat().st_mode & 0o777) == 0o700
    assert ((output / "qualification").stat().st_mode & 0o777) == 0o700
    assert ((output / "qualification/manifest.json").stat().st_mode & 0o777) == 0o600
    with pytest.raises(FileExistsError):
        write_bundle(output, files, report, REPOSITORY)


def test_new_structures_fail_on_forged_math_and_scientific_claims() -> None:
    cases = (training_cases()[-1], *development_cases(), *qualification_cases(1337))
    for case in cases:
        for solution in case.worked_solutions:
            verify_case(replace(case, worked_solutions=()), solution)
        original = case.worked_solutions[0]
        index = next(
            i for i, step in enumerate(original.steps) if isinstance(step.result, Quantity)
        )
        step = original.steps[index]
        assert isinstance(step.result, Quantity)
        invalid = replace(step, result=replace(step.result, magnitude=step.result.magnitude + 1))
        with pytest.raises(ValueError, match="independent step verification"):
            verify_case(
                case,
                replace(
                    original,
                    steps=(
                        *original.steps[:index],
                        invalid,
                        *original.steps[index + 1 :],
                    ),
                ),
            )
        foreign = replace(case, task=replace(case.task, id="protected-pse-or-action-instance"))
        with pytest.raises(ValueError, match="reviewed C02 task"):
            verify_case(foreign, original)

    low, wide = development_cases()
    wide_solution = wide.worked_solutions[0]
    with pytest.raises(ValueError, match="independent claim verification"):
        verify_case(wide, replace(wide_solution, claims=low.worked_solutions[0].claims))

    flight = cases[0]
    first = flight.worked_solutions[0]
    wrong_estimator = replace(
        first.steps[0],
        expression=op(
            Operator.DIVIDE,
            op(Operator.MULTIPLY, "elapsed", "gravity"),
            "two",
        ),
    )
    with pytest.raises(ValueError, match="independent step verification"):
        verify_case(flight, replace(first, steps=(wrong_estimator, first.steps[1])))

    reversal = cases[-1]
    submitted = reversal.worked_solutions[0]
    conclusion = submitted.steps[1].result
    assert isinstance(conclusion, Finding)
    counterfeit = Finding(
        "The endpoint velocity is downward."
        if conclusion.statement.endswith("upward.")
        else "The endpoint velocity is upward."
    )
    with pytest.raises(ValueError, match="independent step verification"):
        verify_case(
            reversal,
            replace(
                submitted,
                steps=(
                    submitted.steps[0],
                    replace(submitted.steps[1], result=counterfeit),
                ),
            ),
        )


def test_extension_rejects_reference_disagreement_and_c02_versions_remain_distinct() -> None:
    original = training_cases()[0]
    legacy = verify_case(original, original.worked_solutions[0])
    new = training_cases()[-1]
    new_receipt = verify_case(new, new.worked_solutions[0])
    assert legacy.authority != new_receipt.authority
    assert legacy.task_hash == canonical_hash(original.task)
    item, *rest = new.reference.endpoints
    wrong = replace(new.reference, endpoints=(replace(item, expected=Quantity(5, METER)), *rest))
    with pytest.raises(ValueError, match="independent endpoint validation"):
        verify_case(replace(new, reference=wrong), new.worked_solutions[0])


def test_protected_digest_and_unexpected_output_name_fail_closed(tmp_path: Path) -> None:
    from projects.reason.supervision import _reject_protected

    files, report = _demo()
    digest = _digest(files["train/answer-only.jsonl"])
    with pytest.raises(ValueError, match="committed protected digest"):
        _reject_protected(files, [digest])
    with pytest.raises(ValueError, match="invalid committed protected"):
        _reject_protected(files, ["not-a-digest"])
    with pytest.raises(ValueError, match="fixed private layout"):
        write_bundle(
            tmp_path / "private", {**files, "../outside": b"synthetic"}, report, REPOSITORY
        )
    assert not (tmp_path / "private").exists()
