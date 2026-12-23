"""Adversarial controls for the separately versioned conversational recovery pilot."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest
from projects.action.operations.a02_dev_execution import ColabCommandError
from projects.reason.conversation import recovery_colab as colab
from projects.reason.conversation import recovery_curriculum as curriculum
from projects.reason.conversation import recovery_pilot as pilot
from projects.reason.conversation import recovery_worker as native
from projects.reason.conversation import verified_evaluation as evaluation
from projects.reason.conversation.core import Number, number_present
from projects.reason.pilot_run import Ledger


def test_colab_bootstrap_seeds_pip_without_ensurepip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = tmp_path / "dispatch.tar"
    work = tmp_path / "work"
    with tarfile.open(bundle, "w") as archive:
        member = tarfile.TarInfo("dispatch.json")
        member.size = 2
        archive.addfile(member, io.BytesIO(b"{}"))
    monkeypatch.setenv("RES960_PAYLOAD_SHA256", hashlib.sha256(bundle.read_bytes()).hexdigest())
    commands = []

    def run(command: list[str], *, check: bool, cwd: Path | None = None) -> None:
        assert check
        commands.append((command, cwd))

    monkeypatch.setattr(subprocess, "run", run)
    boot = colab._BOOT.replace("/content/res960-dispatch.tar", str(bundle))
    boot = boot.replace("/content/res960", str(work))
    exec(compile(boot, "<colab bootstrap>", "exec"), {})
    venv = str(work / ".venv")
    python = str(work / ".venv/bin/python")
    assert commands[0] == ([sys.executable, "-m", "venv", "--without-pip", venv], None)
    assert commands[1] == (
        [
            sys.executable,
            "-m",
            "pip",
            "--python",
            python,
            "install",
            "--disable-pip-version-check",
            "--no-deps",
            "pip==25.3",
        ],
        None,
    )
    assert commands[2][0][:3] == [python, "-m", "pip"]
    assert commands[3] == (
        [
            python,
            "-m",
            "projects.reason.conversation.recovery_remote",
            str(work),
        ],
        work,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("+18 mm", True),
        ("1.8 cm", True),
        (r"\frac{9}{500} \text{m}", True),
        ("18 kg", False),
        ("\N{MINUS SIGN}0.018 m", False),
        ("18 cm", False),
        ("0.0179 m", True),
        ("0.018", None),
        ("0.018 furlong", None),
    ],
)
def test_signed_number_with_explicit_units(text: str, expected: bool | None) -> None:
    assert evaluation.check_number(text, Number("lower", 0.018, "m", 0.0005)) is expected


def _rubric() -> evaluation.Rubric:
    return evaluation.Rubric(
        "example",
        "Calculate the trial B net force based on its load and offset.",
        ((Number("trial B net force", 110, "N", 0.5),),),
        "Uses trial B's matching load and offset.",
        "Copies an operand from trial A.",
    )


def _review(rub: evaluation.Rubric, text: str, value: str) -> dict[str, Any]:
    return {
        "binding": evaluation.digest([evaluation.VERSION, rub.case_id, rub.question, text, True]),
        "alternative": 0,
        "severe": False,
        "axes": {
            name: {
                "status": "pass",
                "reason": "Fixture checked against the scoped evidence.",
                "start": 0,
                "quote": text,
            }
            for name in evaluation.AXES
        },
        "endpoints": {
            "trial B net force": {
                "start": text.index(value),
                "quote": value,
                "context_start": 0,
                "context": text,
            }
        },
    }


def test_res957_unsigned_match_and_res960_scoped_endpoint() -> None:
    rub = _rubric()
    text = "In trial B the net force is 0.110 kN."
    good = {"text": text, "complete": True}
    review = _review(rub, text, "0.110 kN")
    assert evaluation.score(rub, good)["joint"] is None
    assert evaluation.score(rub, good, review)["joint"] is True
    assert evaluation.score(rub, None)["completion"] == "missing"
    assert evaluation.score(rub, {**good, "complete": False})["joint"] is False
    wrong = "The reported load in trial A is 110 N. The trial B net force is unknown."
    review = _review(rub, wrong, "110 N")
    assert number_present(wrong, rub.alternatives[0][0])
    for axis in ("endpoint_identity", "operand_grounding"):
        review["axes"][axis]["status"] = "fail"
    result = evaluation.score(rub, {"text": wrong, "complete": True}, review)
    assert result["joint"] is False and result["numeric"] is None
    with pytest.raises(ValueError, match="another question or reply"):
        evaluation.score(rub, good, review)


def test_a_review_cannot_crop_a_sign_or_waive_mathematics() -> None:
    rub = _rubric()
    text = "In trial B the net force is - 110 N."
    output = {"text": text, "complete": True}
    review = _review(rub, text, "110 N")
    with pytest.raises(ValueError, match="cuts a sign"):
        evaluation.score(rub, output, review)
    review = _review(rub, text, "- 110 N")
    review["axes"]["mathematics"]["status"] = "inapplicable"
    with pytest.raises(ValueError, match="requires mathematical review"):
        evaluation.score(rub, output, review)


def test_interval_bound_omissions_and_scientific_claims() -> None:
    r = evaluation.Rubric(
        "bounded",
        "Give the trial difference interval and what it supports.",
        ((Number("lower", 0.010, "m", 0.0001), Number("upper", 0.028, "m", 0.0001)),),
        "Only a positive bound is established.",
        "Ascribes causal effect or probability.",
        ("uncertainty",),
    )
    quote = "[1.0, 2.8] cm"
    text = f"The true difference interval is {quote}. The protocol caused the increase."
    review = _review(r, text, quote)
    component = review["endpoints"].pop("trial B net force")
    review["endpoints"]["lower"] = {**component, "bound": 0}
    output = {"text": text, "complete": True}
    with pytest.raises(ValueError, match="missing or extra endpoint"):
        evaluation.score(r, output, review)
    review["endpoints"]["upper"] = {**component, "bound": 1}
    review["axes"]["claim_support"]["status"] = "fail"
    result = evaluation.score(r, output, review)
    assert result["numeric"] is True
    assert result["joint"] is False
    review["axes"]["uncertainty"]["status"] = "inapplicable"
    with pytest.raises(ValueError, match="cannot be waived"):
        evaluation.score(r, output, review)


def test_arithmetic_fail_cannot_be_cleared_by_plausible_endpoint() -> None:
    r = _rubric()
    text = "110 N / 2 = 40 N.\nThe trial B net force is 110 N."
    review = _review(r, text, "110 N")
    review["endpoints"]["trial B net force"]["start"] = text.rindex("110 N")
    result = evaluation.score(r, {"text": text, "complete": True}, review)
    assert result["axes"]["mathematics"] == "fail"
    assert result["joint"] is False


def test_registered_stop_is_neither_a_visible_token_nor_a_cap() -> None:
    assert native.termination([7, 151643, 151643], 3) == ([7], "end_of_text", 2)
    assert native.termination([7, 151645, 151643], 3) == ([7], "chat_end", 2)
    assert native.termination([5, 6, 7], 3) == ([5, 6, 7], "limit", 3)
    with pytest.raises(ValueError, match="non-padding"):
        native.termination([7, 151645, 42], 3)
    with pytest.raises(ValueError, match="short completion"):
        native.termination([5], 3)


class _Tokenizer:
    eos_token = "<|im_end|>"
    all_special_ids = (151645, 151643)

    def encode(self, text: str, **_: Any) -> list[int]:
        return [151645] if self.eos_token in text else [1]

    def apply_chat_template(self, messages: Any, **_: Any) -> list[int]:
        return [1, 2] if len(messages) == 1 else [1, 2, 3, 151645]

    def decode(self, ids: list[int]) -> str:
        return "Worked answer." + self.eos_token


def test_train_token_boundary_and_resize(monkeypatch: pytest.MonkeyPatch) -> None:
    t = _Tokenizer()
    rows = [
        {
            "messages": [
                {"role": "user", "content": "Question"},
                {"role": "assistant", "content": "Worked answer."},
            ]
        }
    ]
    assert native.audit_targets(t, rows) == {"rows": 1, "tokens": 2, "max_row": 4}
    monkeypatch.setattr(native, "TRAIN_LIMIT", 3)
    with pytest.raises(ValueError, match="would not survive"):
        native.audit_targets(t, rows)
    rows[0]["messages"][1]["content"] += t.eos_token
    with pytest.raises(ValueError, match="control token"):
        native.audit_targets(t, rows)


def test_reserved_final_delivery_is_bounded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[tuple[int, int]] = []

    def decode(_tokenizer: Any, _model: Any, rows: Any, cap: int, _seed: int) -> Any:
        seen.append((len(rows[0]), cap))
        if cap == native.RESERVE:
            return [("End result.", "chat_end", 4)], 0.1
        return [("Partial working", "limit", cap), ("Done natively", "end_of_text", 4)], 0.2

    monkeypatch.setattr(native, "_decode", decode)
    path = tmp_path / "delivered.jsonl"
    native.generate(
        _Tokenizer(),
        object(),
        [{"id": str(i), "messages": [{"role": "user", "content": "Solve."}]} for i in range(2)],
        path,
        label="B",
        budget=2048,
        seed=960,
    )
    a, b = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert seen == [(1, 2048 - 384), (3, 384)]
    assert a["complete"] and a["text"].endswith("End result.")
    assert a["final_tokens"] + a["work_tokens"] <= a["budget"]
    assert b["complete"] and b["final_stop"] is None


def test_frozen_splits_and_answer_blind_dispatch(tmp_path: Path) -> None:
    root = tmp_path / "private"
    manifest = pilot.freeze(root)
    assert manifest["registered_slots"] == 272
    assert manifest["generated_token_ceiling"] == 1097728
    cohorts = pilot.cases()
    assert len(cohorts["teacher"]) == len(cohorts["comparison"]) == 48
    assert len({c.family for c in cohorts["comparison"]}) == 12
    assert {c.domain for c in cohorts["comparison"]} == set(range(1, 9))
    bundle, _ = colab._bundle(root, "budget", Ledger(root / "ledger.jsonl"), None)
    with tarfile.open(fileobj=io.BytesIO(bundle)) as archive:
        assert not any("reference" in name or "train" in name for name in archive.getnames())
        for b in native.BUDGETS:
            object_ = archive.extractfile(f"budget-{b}.jsonl")
            assert object_ is not None
            rows = [json.loads(line) for line in object_.read().splitlines()]
            assert rows == [c.visible() for c in cohorts["budget"]]
    _, b_job, c_job = pilot.jobs("comparison", 4096)
    assert (b_job.targeted, b_job.seed, b_job.budget) == (c_job.targeted, c_job.seed, c_job.budget)
    assert not b_job.adapter and c_job.adapter


def test_receipt_binding_and_missing_rows(tmp_path: Path) -> None:
    c = pilot.cases()["budget"][0]
    path = tmp_path / "budget-2048.jsonl"
    output = dict(
        id=c.id,
        label="budget-2048",
        seed=960,
        budget=2048,
        text="Visible.",
        complete=True,
        work_stop="chat_end",
        final_stop=None,
        work_tokens=4,
        final_tokens=0,
        prompt_sha256=hashlib.sha256(c.item.prompt.encode()).hexdigest(),
    )
    path.write_bytes(pilot._json(output) + b'{"torn":')
    with pytest.raises(ValueError, match="unbound"):
        pilot.evaluate(tmp_path, "budget", {})
    Ledger(tmp_path / "ledger.jsonl").append(
        "artifact", name=path.name, sha256=pilot._sha(path.read_bytes())
    )
    packets, results = pilot.evaluate(tmp_path, "budget", {})
    assert len(packets) == 1 and len(results) == 16
    assert sum(row["completion"] == "missing" for row in results) == 15
    assert all(row["joint"] is None for row in results)


def test_selection_keeps_whole_verified_pairs_only() -> None:
    cases = pilot.cases()["teacher"]
    results = [
        {
            "case": case,
            "output": {"text": "Visible answer."},
            "key": case.id,
            "joint": i != 1,
            "severe": False,
        }
        for i, case in enumerate(cases)
    ]
    rows, report = pilot._training_rows(results)
    assert len(rows) == 46
    assert not {row["id"] for row in rows} & {c.id for c in cases[:2]}
    assert len(report["retained"]) == len(rows)
    assert rows[0]["messages"][0] == curriculum.prompt(cases[2], True)["messages"][0]


def test_no_admission_or_cuda_before_registered_authority(tmp_path: Path) -> None:
    root = tmp_path / "private"
    pilot.freeze(root)
    with pytest.raises(ValueError, match="owner"):
        colab.dispatch(root, "budget", "unapproved", "", None)
    assert not (root / "ledger.jsonl").exists()
    with pytest.raises(ValueError, match="idle"):
        colab._verify_preflight({"active_assignment_count": 1}, [], "budget")
    assert pilot._bounds([(None, True), (False, None), (True, False)]) == (-1, 1)


def test_equivalent_native_work_is_not_mistaken_for_invalid_arithmetic() -> None:
    compatible = (
        "100 cm = 1 m",
        "300 N = 0.3 kN",
        "0.50 = 50%",
        "100% = 1.0",
        "- 4.905 \N{MULTIPLICATION SIGN} 0.3 = 1.4715",
        "- -4.905 \N{MULTIPLICATION SIGN} 0.3 = -1.4715",
    )
    for text in compatible:
        result = evaluation.score(_rubric(), {"text": text, "complete": True})
        assert result["joint"] is None
        assert result["equations"] == 1
    for text in (
        "300 N = 0.6 kN",
        "100 cm = 100 kg",
        "- -4.905 \N{MULTIPLICATION SIGN} 0.3 = 1.4715",
    ):
        assert evaluation.score(_rubric(), {"text": text, "complete": True})["joint"] is False


def test_symbolic_ratio_and_percent_do_not_fail_before_review() -> None:
    result = evaluation.score(_rubric(), {"text": "ratio = 0.50 = 50%", "complete": True})
    assert result["joint"] is None and result["equations"] == 1
    assert evaluation.check_number("0.50", Number("fraction in percent", 50, "%", 0.5)) is None


def test_directional_syntax_needs_a_registered_coordinate() -> None:
    velocity = Number("end velocity", -0.07, "m/s", 0.001)
    assert evaluation.check_number("0.07 m/s downward", velocity) is None
    assert (
        evaluation.check_number("0.07 m/s downward", velocity, positive_direction="upward") is True
    )
    assert evaluation.check_number(r"-0.07 \mathrm{m\,s^{-1}}", velocity) is True
    assert (
        evaluation.check_number("+0.07 m/s downward", velocity, positive_direction="upward")
        is False
    )


def test_partial_review_receipt_does_not_seal_decision(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import sys

    root = tmp_path / "private"
    pilot.freeze(root)
    verdict = tmp_path / "review.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "recovery",
            str(root),
            "review",
            "budget",
            str(verdict),
        ],
    )
    first = b'{"partial":true}'
    verdict.write_bytes(first)
    slots: list[dict[str, Any]] = [
        {"job": job.name, "case": case, "joint": None, "severe": None}
        for job in pilot.jobs("budget", 2048)
        for case in pilot.cases()["budget"]
    ]
    monkeypatch.setattr(pilot, "read_review", lambda *_: slots)
    with pytest.raises(ValueError, match="scientific review"):
        pilot.main()
    assert (root / f"budget-review-{pilot._sha(first)}.json").read_bytes() == first
    assert not (root / "budget-verdicts.json").exists()
    submitted = b'{"partial":false}'
    for row in slots:
        row.update(joint=True, severe=False, completion="complete", output=None)
    verdict.write_bytes(submitted)
    pilot.main()
    assert (root / "budget-verdicts.json").read_bytes() == submitted


def test_uncertain_allocation_binds_endpoint_before_stopping(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = tmp_path / "private"
    pilot.freeze(root)
    events: list[str] = []

    class _CLI:
        target_endpoint: str | None = None

        def start_watchdog(self, name: str, receipt: Path) -> str:
            self.receipt = receipt
            return name

        def new(self, name: str) -> bool:
            events.append("ambiguous allocation")
            raise ColabCommandError(
                ["colab", "new"], timed_out=True, timeout=30, stdout="", stderr=""
            )

        def hardware(self, name: str) -> str:
            self.target_endpoint = "fake-endpoint"
            events.append("bind endpoint")
            return "T4"

        def stop(self, name: str) -> bool:
            assert json.loads((self.receipt.parent / "control.json").read_bytes()) == {
                "target_endpoint": "fake-endpoint",
            }
            events.append("stop")
            return True

        def verify_absent(self, name: str) -> bool:
            assert self.target_endpoint == "fake-endpoint"
            events.append("verify absence")
            return True

        def finish_watchdog(self, watchdog: str, verified: bool) -> None:
            assert verified
            events.append("disarm")

    monkeypatch.setattr(colab, "ColabCLI", _CLI)
    monkeypatch.setattr(
        colab,
        "_snapshot",
        lambda: {
            "balance": 10,
            "usage_rate_cu_per_hour": 0,
            "active_assignment_count": 0,
        },
    )
    with pytest.raises(ColabCommandError):
        colab._dispatch(root, "budget", "test-plan", "fixture only", None)
    assert events == ["ambiguous allocation", "bind endpoint", "stop", "verify absence", "disarm"]
    assert Ledger(root / "ledger.jsonl").of("teardown")[0]["absent"]


def test_training_gain_must_also_beat_the_untouched_foundation() -> None:
    registered = pilot.cases()["comparison"][:10]
    rows: list[dict[str, Any]] = [
        {
            "case": c,
            "job": arm,
            "output": None,
            "axes": {},
            "complete": True,
            "numeric": None,
            "severe": False,
            "joint": arm != "B",
            "completion": "complete",
            "correctness": "pass" if arm != "B" else "fail",
        }
        for c in registered
        for arm in ("A", "B", "C")
    ]
    report = pilot.comparison(rows)
    assert report["case_delta_bounds"] == (10, 10)
    assert report["case_delta_over_native_bounds"] == (0, 0)
    assert report["decision"] == "NO_CANDIDATE"
