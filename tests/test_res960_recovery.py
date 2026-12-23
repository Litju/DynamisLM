"""Adversarial controls for the separately versioned conversational recovery pilot."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
from projects.action.operations import a02_execution
from projects.action.operations.a02_dev_execution import ColabCommandError
from projects.reason.conversation import recovery_colab as colab
from projects.reason.conversation import recovery_curriculum as curriculum
from projects.reason.conversation import recovery_decode as decode
from projects.reason.conversation import recovery_pilot as pilot
from projects.reason.conversation import recovery_remote as remote
from projects.reason.conversation import recovery_worker as native
from projects.reason.conversation import verified_evaluation as evaluation
from projects.reason.conversation.core import Number, number_present
from projects.reason.pilot_run import Ledger


def test_environment_seeds_pip_without_ensurepip_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []

    def run(command: Any, **_: Any) -> None:
        commands.append(list(command))

    monkeypatch.setattr(subprocess, "run", run)
    directory = tmp_path / "budget-0"
    directory.mkdir()
    python = str(tmp_path / ".venv/bin/python")
    assert remote._environment(directory, io.StringIO()) == python
    assert commands[0] == [
        sys.executable,
        "-m",
        "venv",
        "--without-pip",
        str(tmp_path / ".venv"),
    ]
    assert commands[1][:5] == [sys.executable, "-m", "pip", "--python", python]
    assert commands[1][-2:] == ["--no-deps", "pip==25.3"]
    assert commands[2][-2:] == [remote.TORCH_INDEX, remote.TORCH]
    assert all(command[:3] == [python, "-m", "pip"] for command in commands[2:])
    assert commands[-1][-1] == "check"
    assert all("==" in item for item in remote.RUNTIME)
    done = len(commands)
    remote._environment(tmp_path / "teacher-0", io.StringIO())
    assert len(commands) == done


def test_nested_setup_failure_reaches_the_exit_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: Any) -> str:
        raise subprocess.CalledProcessError(1, ["python3", "-m", "venv"])

    monkeypatch.setattr(remote, "_environment", broken)
    assert remote.launch(tmp_path) == 1
    assert json.loads((tmp_path / "exit.json").read_bytes()) == {"returncode": 1}
    assert "CalledProcessError" in (tmp_path / "worker.log").read_text()


def test_dead_worker_without_an_exit_record_is_not_running(tmp_path: Path) -> None:
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    # The unreaped child stays a zombie, as it does under a notebook kernel.
    (tmp_path / "pid.json").write_text(json.dumps({"pid": process.pid}))
    deadline = time.monotonic() + 10
    while remote._alive(process.pid) and time.monotonic() < deadline:
        time.sleep(0.01)
    report = remote.probe(tmp_path)
    process.wait()
    assert report["running"] is False and report["returncode"] is None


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

    def decode(self, ids: list[int], **_: Any) -> str:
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


def test_reserved_final_delivery_is_bounded_and_resumable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[tuple[Any, int, int]] = []
    stop = native.STOP_IDS[0]

    def run(_model: Any, requests: list[Any], **options: Any) -> int:
        assert options["slots"] == 16 and options["stop_ids"] == native.STOP_IDS
        queue = list(requests)
        while queue:
            request = queue.pop(0)
            seen.append((request.key, request.limit, request.seed))
            assert len(request.tokens) + request.limit <= options["capacity"]
            position, closing = request.key
            capped = not closing and position % 2 == 0
            request.reply = [5] * request.limit if capped else [5, stop]
            follow_up = options["finished"](request)
            if follow_up is not None:
                queue.insert(0, follow_up)
        return 1

    monkeypatch.setattr(native, "run", run)
    rows = [{"id": str(i), "messages": [{"role": "user", "content": "Solve."}]} for i in range(3)]
    order = [row["id"] for row in rows]
    options: dict[str, Any] = {"label": "B", "budget": 2048, "seed": 960, "order": order}
    path = tmp_path / "delivered.jsonl"
    native.generate(_Tokenizer(), object(), rows, path, **options)
    result = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert [key for key, _, _ in seen] == [(0, False), (0, True), (1, False), (2, False), (2, True)]
    assert [limit for _, limit, _ in seen] == [1664, 384, 1664, 1664, 384]
    assert len({value for _, _, value in seen}) == 5
    assert [row["id"] for row in result] == order
    a, b = result[:2]
    assert (a["work_stop"], a["work_tokens"], a["final_stop"]) == ("limit", 1664, "chat_end")
    assert a["complete"] and a["final_tokens"] + a["work_tokens"] <= a["budget"]
    assert b["complete"] and b["final_stop"] is None and b["final_tokens"] == 0
    # A resumed job keeps the registered random stream of its missing rows.
    first = {key: value for key, _, value in seen}
    seen.clear()
    native.generate(_Tokenizer(), object(), rows[2:], tmp_path / "resumed.jsonl", **options)
    assert {key: value for key, _, value in seen} == {
        key: value for key, value in first.items() if key[0] == 2
    }
    with pytest.raises(ValueError, match="registered order"):
        native.generate(
            _Tokenizer(), object(), rows, tmp_path / "x", **{**options, "order": order[:2]}
        )


def test_slot_decoding_matches_a_plain_forward_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    """Needs the worker environment. Refilled and moved slots must not change any token."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3Config(
        vocab_size=300,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        attn_implementation="sdpa",
    )
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(config, dtype=torch.float32).eval()
    # A T4 has no efficient kernel for unequal head counts.
    attend = torch.nn.functional.scaled_dot_product_attention
    calls = []

    def spy(query: Any, key: Any, value: Any, **options: Any) -> Any:
        assert query.shape[1] == key.shape[1] and not options.get("enable_gqa")
        calls.append(query.shape[0])
        if len(calls) == 1:
            raise torch.cuda.OutOfMemoryError
        return attend(query, key, value, **options)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", spy)
    replies = []

    def finished(request: Any) -> Any:
        replies.append(request)
        if request.key[1] or request.reply[-1] in (7, 8):
            return None
        tokens = [*request.tokens, *request.reply, 9]
        return decode.Request((request.key[0], True), tokens, 10, request.seed + 1)

    decode.run(
        model,
        [
            decode.Request((i, False), list(range(9, 14 + 3 * i)), 20 + i % 4 * 9, 2 * i)
            for i in range(9)
        ],
        slots=8,
        capacity=120,
        stop_ids=(7, 8),
        sampling={"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20},
        finished=finished,
        label="test",
    )
    monkeypatch.undo()
    cache = decode._reserve(model, 2, 30)
    assert not any(buffer.any() for buffer in (*cache.keys, *cache.values))
    # The first allocation ran out of memory, so four of the eight slots were given up.
    assert max(calls) == 4 and sum(not r.key[1] for r in replies) == 9
    for reply in replies:
        generator = torch.Generator().manual_seed(reply.seed)
        uniforms = torch.rand(reply.limit, generator=generator)[: len(reply.reply)]
        with torch.inference_mode():
            logits = model(input_ids=torch.tensor([reply.tokens + reply.reply[:-1]])).logits[0]
        expected = decode.choose(logits[len(reply.tokens) - 1 :], uniforms, 0.7, 0.8, 20)
        assert expected.tolist() == reply.reply


def test_frozen_splits_and_answer_blind_dispatch(tmp_path: Path) -> None:
    root = tmp_path / "private"
    manifest = pilot.freeze(root)
    assert manifest["registered_slots"] == 272
    assert manifest["generated_token_ceiling"] == 1097728
    cohorts = pilot.cases()
    assert len(cohorts["teacher"]) == len(cohorts["comparison"]) == 48
    assert len({c.family for c in cohorts["comparison"]}) == 12
    assert {c.domain for c in cohorts["comparison"]} == set(range(1, 9))
    assert manifest["batch"] == native.BATCH == 16
    bundle = colab._bundle(root, "budget", Ledger(root / "ledger.jsonl"), None)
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
        colab.dispatch(root, ("budget",), "unapproved", "", None)
    assert not (root / "ledger.jsonl").exists()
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


IDLE = {"balance": 450.93, "usage_rate_cu_per_hour": 0, "active_assignment_count": 0}
NO_CARRY: dict[str, Any] = {"allocations": 0, "elapsed_seconds": 0.0, "initial_balance": None}


def test_every_earlier_allocation_is_charged(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    carried = {"allocations": 1, "elapsed_seconds": 94.485, "initial_balance": 450.93}
    assert colab._allowed_seconds(IDLE, NO_CARRY, ledger, 85 * 60) == 85 * 60
    assert colab._allowed_seconds(IDLE, carried, ledger, 10**6) == int(215 * 60 - 94.485)
    spent = {**IDLE, "balance": 446.43}
    # 4.5 of 5.5 CU are gone, so one CU at the maximum rate remains.
    assert colab._allowed_seconds(spent, carried, ledger, 10**6) == pytest.approx(2400, abs=1)
    with pytest.raises(ValueError, match="too small"):
        colab._allowed_seconds({**IDLE, "balance": 445.5}, carried, ledger, 10**6)
    with pytest.raises(ValueError, match="idle"):
        colab._allowed_seconds({**IDLE, "active_assignment_count": 1}, NO_CARRY, ledger, 3600)
    for number in range(3):
        ledger.append("allocation", before=IDLE, seconds=60, session=str(number))
        ledger.append("released", elapsed_seconds=60.0)
    with pytest.raises(ValueError, match="number of allocations"):
        colab._allowed_seconds(IDLE, carried, ledger, 3600)


def test_sealed_attempt_is_carried_without_changing_it(tmp_path: Path) -> None:
    prior = tmp_path / "prior"
    prior.mkdir()
    ledger = Ledger(prior / "ledger.jsonl")
    ledger.append("dispatch", before=IDLE, plan="old")
    with pytest.raises(ValueError, match="sealed"):
        pilot.carried_use(prior)
    ledger.append("finished", elapsed_seconds=94.485, success=False)
    raw = (prior / "ledger.jsonl").read_bytes()
    carried = pilot.carried_use(prior)
    assert (carried["allocations"], carried["elapsed_seconds"]) == (1, 94.485)
    assert carried["ledger_sha256"] == pilot._sha(raw)
    assert (prior / "ledger.jsonl").read_bytes() == raw


def test_completed_calibration_is_carried_without_a_second_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prior = tmp_path / "prior"
    pilot.freeze(prior)
    plan = pilot._sha((prior / "plan.json").read_bytes())
    ledger = Ledger(prior / "ledger.jsonl")
    ledger.append("allocation", number=1, before=IDLE, plan=plan)
    for job in pilot.jobs("budget", 4096):
        lines = []
        for case in pilot.cases()["budget"]:
            text = curriculum.prompt(case, False)["messages"][0]["content"]
            row = {
                "id": case.id,
                "label": job.name,
                "seed": 960,
                "budget": job.budget,
                "batch": 0,
                "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "text": " ",
                "complete": False,
                "work_stop": "chat_end",
                "final_stop": None,
                "work_tokens": 1,
                "final_tokens": 0,
                "batch_seconds": 2.0,
                "final_batch_seconds": 1.0,
            }
            lines.append(json.dumps(row) + "\n")
        raw = "".join(lines).encode()
        (prior / f"{job.name}.jsonl").write_bytes(raw)
        ledger.append("artifact", name=f"{job.name}.jsonl", sha256=pilot._sha(raw), stage="budget")
    raw = b"{}\n"
    (prior / "budget-verdicts.json").write_bytes(raw)
    monkeypatch.setattr(
        pilot,
        "read_review",
        lambda root, stage, _: [
            {**row, "joint": True, "severe": False} for row in pilot.evaluate(root, stage, {})[1]
        ],
    )
    decision = pilot.choose_budget(prior, pilot.read_review(prior, "budget", raw))
    assert decision["generation"]["budget-2048"]["observed_generation_seconds"] == 3.0
    with pytest.raises(ValueError, match="open or unverified"):
        pilot.carried_use(prior)
    ledger.append("released", verified=True, elapsed_seconds=2000.0)

    root = tmp_path / "next"
    carried = pilot.freeze(root, prior)["carried"]
    assert (carried["allocations"], carried["elapsed_seconds"]) == (1, 2000.0)
    assert carried["initial_balance"] == IDLE["balance"]
    assert (root / "budget.json").read_bytes() == (prior / "budget.json").read_bytes()
    assert colab._complete(root, "budget") and not colab._complete(root, "teacher")
    assert colab._bundle(root, "teacher", Ledger(root / "ledger.jsonl"), None)

    # Later results, or evidence the ledger does not bind, cannot be carried.
    uncollected = prior / "live/teacher.0/teacher-960.jsonl"
    uncollected.parent.mkdir(parents=True)
    uncollected.write_text("{}\n")
    with pytest.raises(ValueError, match="only completed reviewed stages"):
        pilot.freeze(tmp_path / "second", prior)
    uncollected.unlink()
    (prior / "teacher-960.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="only completed reviewed stages"):
        pilot.freeze(tmp_path / "third", prior)
    (prior / "teacher-960.jsonl").unlink()

    # A reviewed teacher stage is carried with its exact TRAIN bytes.
    for job in pilot.jobs("teacher", decision["budget"]):
        raw = "".join(
            _reply(prior, asdict(job), curriculum.prompt(case, False))
            for case in pilot.cases()["teacher"]
        ).encode()
        (prior / f"{job.name}.jsonl").write_bytes(raw)
        ledger.append("artifact", name=f"{job.name}.jsonl", sha256=pilot._sha(raw), stage="teacher")
    (prior / "teacher-verdicts.json").write_bytes(b"{}\n")
    rows, report = pilot._training_rows(pilot.read_review(prior, "teacher", b""))
    train = b"".join(pilot._json(row) for row in rows)
    report |= {"status": "READY_FOR_RIGHTS_ADMISSION", "train_sha256": pilot._sha(train)}
    (prior / "train.jsonl").write_bytes(train)
    with pytest.raises(ValueError, match="only completed reviewed stages"):
        pilot.freeze(tmp_path / "unreviewed", prior)
    (prior / "teacher-report.json").write_bytes(pilot._json(report))
    trained = tmp_path / "trained"
    pilot.freeze(trained, prior)
    assert pilot.verified_train(trained) == train
    assert colab._complete(trained, "teacher") and not colab._complete(trained, "selection")
    # A TRAIN file and report that agree with each other but not with the review are refused.
    altered = train.replace(b"Visible.", b"Altered.", 1)
    (prior / "train.jsonl").write_bytes(altered)
    report["train_sha256"] = pilot._sha(altered)
    (prior / "teacher-report.json").write_bytes(pilot._json(report))
    with pytest.raises(ValueError, match="no longer replays"):
        pilot.freeze(tmp_path / "altered", prior)
    screened = prior / "live/selection.0/select-B.jsonl"
    screened.parent.mkdir(parents=True)
    screened.write_text("{}\n")
    with pytest.raises(ValueError, match="only completed reviewed stages"):
        pilot.freeze(tmp_path / "screened", prior)
    screened.unlink()
    with (prior / "budget-4096.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="evidence differs"):
        pilot.freeze(tmp_path / "fourth", prior)


class _VM:
    """A local stand-in for the CLI. It runs the real start and probe cells in process."""

    target_endpoint: str | None = None

    def __init__(self, content: Path, events: list[str]) -> None:
        self.content, self.events = content, events
        self.drop_calls: list[int] = []
        self.calls = 0

    def start_watchdog(self, name: str, receipt: Path) -> str:
        self.events.append("watchdog")
        return name

    def watchdog_alive(self, watchdog: Any) -> bool:
        return True

    def new(self, name: str) -> bool:
        self.events.append("new")
        return True

    def hardware(self, name: str) -> str:
        self.target_endpoint = "endpoint"
        return "T4"

    def upload(self, name: str, local: Path, where: str) -> bool:
        Path(where).write_bytes(local.read_bytes())
        return True

    def download(self, name: str, where: str, local: Path) -> bool:
        local.write_bytes(Path(where).read_bytes())
        return True

    def _run(self, command: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
        self.calls += 1
        if self.calls in self.drop_calls:
            # Connection loss, and a remote exception behind a zero exit status.
            return subprocess.CompletedProcess(command, 0, "RuntimeError: Connection was lost.", "")
        cell = Path(command[command.index("--file") + 1]).read_text()
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            exec(compile(cell, "<cell>", "exec"), {})
        return subprocess.CompletedProcess(command, 0, stream.getvalue(), "")

    def stop(self, name: str) -> bool:
        self.events.append("stop")
        return True

    def verify_absent(self, name: str) -> bool:
        self.events.append("absent")
        return True

    def finish_watchdog(self, watchdog: Any, verified: bool) -> None:
        self.events.append("disarm" if verified else "watchdog keeps running")


def _reply(directory: Path, job: dict[str, Any], row: dict[str, Any]) -> str:
    text = row["messages"][0]["content"]
    return (
        json.dumps(
            {
                "id": row["id"],
                "label": job["name"],
                "seed": job["seed"],
                "budget": job["budget"],
                "position": 0,
                "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "text": "Visible.",
                "complete": True,
                "work_stop": "chat_end",
                "final_stop": None,
                "work_tokens": 4,
                "final_tokens": 0,
                "job_started": 1.0,
                "job_seconds": 1.0,
            }
        )
        + "\n"
    )


def _harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: list[int]
) -> tuple[Path, list[str], list[_VM]]:
    root, content = tmp_path / "private", tmp_path / "content"
    content.mkdir()
    pilot.freeze(root)
    events: list[str] = []
    machines: list[_VM] = []

    def machine() -> _VM:
        machines.append(_VM(content, events))
        return machines[-1]

    def start(directory: Path) -> int:
        """Answer at most the next ``limit`` slots of each job, then exit."""
        (directory / "pid.json").write_text('{"pid": 0}')
        output = directory / "output"
        output.mkdir()
        request = json.loads((directory / "dispatch.json").read_bytes())
        allowed = limit.pop(0)
        for job in request["jobs"]:
            rows = (directory / f"{job['name']}.jsonl").read_text().splitlines()
            events.append(f"{job['name']}:{len(rows)}")
            (output / f"{job['name']}.jsonl").write_text(
                "".join(_reply(directory, job, json.loads(row)) for row in rows[:allowed])
            )
        (directory / "worker.log").write_text("done\n")
        (directory / "exit.json").write_text(json.dumps({"returncode": int(allowed < 8)}))
        return 0

    assigned = {
        "balance": 450.9,
        "usage_rate_cu_per_hour": 1.32,
        "active_assignment_count": 1,
    }

    def snapshot() -> dict[str, Any]:
        if events.count("new") == events.count("absent"):
            return IDLE
        name = Ledger(root / "ledger.jsonl").of("allocation")[-1]["session"]
        return {**assigned, "active_sessions": [{"name": name}]}

    monkeypatch.setattr(colab, "ColabCLI", machine)
    monkeypatch.setattr(colab, "CONTENT", str(content))
    monkeypatch.setattr(colab, "REMOTE", str(content / "res960"))
    monkeypatch.setattr(colab, "POLL_SECONDS", 0)
    monkeypatch.setattr(colab, "_colab_read", _VM._run)
    monkeypatch.setattr(colab, "_snapshot", snapshot)
    monkeypatch.setattr(remote, "start", start)
    return root, events, machines


def _allocate(root: Path, monkeypatch: pytest.MonkeyPatch, *stages: str) -> None:
    # Each run binds the module-level transport to the newest machine.
    manifest = json.loads((root / "plan.json").read_bytes())
    colab._allocate(root, stages, manifest, "test-plan", "fixture only", None, None)


def test_interrupted_stage_resumes_only_missing_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, events, machines = _harness(tmp_path, monkeypatch, [3, 8])
    transport = _VM(tmp_path / "content", events)
    transport.drop_calls = [1, 3]
    monkeypatch.setattr(colab, "_colab_read", transport._run)
    with pytest.raises(RuntimeError, match="before its registered stages"):
        _allocate(root, monkeypatch, "budget")
    assert events[-3:] == ["stop", "absent", "disarm"]
    assert {len(ids) for ids in pilot.missing(root, "budget").values()} == {5}
    # The dropped start was repeated without a second worker.
    assert events.count("budget-2048:8") == 1
    # The VM is gone. The next one receives only the unanswered slots.
    shutil.rmtree(tmp_path / "content/res960")
    _allocate(root, monkeypatch, "budget")
    assert events.count("budget-2048:5") == events.count("budget-4096:5") == 1
    assert not any(pilot.missing(root, "budget").values())
    packets, results = pilot.evaluate(root, "budget", {})
    assert len(packets) == len(results) == 16
    ledger = Ledger(root / "ledger.jsonl")
    assert [r["returncode"] for r in ledger.of("collected")] == [1, 0]
    assert len(ledger.of("released")) == 2 and all(r["verified"] for r in ledger.of("released"))
    with pytest.raises(ValueError, match="already complete"):
        _allocate(root, monkeypatch, "budget")
    with pytest.raises(ValueError, match="registered order"):
        _allocate(root, monkeypatch, "budget", "comparison")
    assert events.count("new") == 2


def test_dead_controller_is_reconciled_at_full_charge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _, _ = _harness(tmp_path, monkeypatch, [])
    ledger = Ledger(root / "ledger.jsonl", atomic=True)
    ledger.append("allocation", session="s", seconds=1200, before=IDLE)
    ledger.append("dispatch", stage="budget", attempt=0)
    live = root / "live/budget.0"
    live.mkdir(parents=True)
    case = pilot.cases()["budget"][0]
    job = {"name": "budget-2048", "seed": 960, "budget": 2048}
    (live / "budget-2048.jsonl").write_text(_reply(live, job, case.visible()))
    with pytest.raises(ValueError, match="still active"):
        colab._reconcile(root, ledger, {**IDLE, "active_assignment_count": 1})
    colab._reconcile(root, ledger, IDLE)
    assert len(pilot.missing(root, "budget")["budget-2048"]) == 7
    assert ledger.of("released")[0]["elapsed_seconds"] == 1200
    before = len(ledger.records)
    colab._reconcile(root, ledger, IDLE)
    assert len(ledger.records) == before


def test_unseen_allocation_keeps_the_watchdog_until_the_account_is_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, events, _ = _harness(tmp_path, monkeypatch, [])

    class _Ambiguous(_VM):
        def new(self, name: str) -> bool:
            events.append("new")
            raise ColabCommandError(
                ["colab", "new"], timed_out=True, timeout=1, stdout="", stderr=""
            )

        def hardware(self, name: str) -> None:  # type: ignore[override]
            return None

    monkeypatch.setattr(colab, "ColabCLI", lambda: _Ambiguous(tmp_path, events))
    with pytest.raises(ColabCommandError):
        _allocate(root, monkeypatch, "budget")
    assert events == ["watchdog", "new", "stop", "watchdog keeps running"]
    ledger = Ledger(root / "ledger.jsonl")
    assert not ledger.of("teardown")[0]["absent"] and not ledger.of("released")[0]["verified"]
    assert ledger.of("released")[0]["elapsed_seconds"] == 20 * 60


def test_forgotten_session_is_stopped_by_its_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI 0.8 can drop a name, after which stop exits 0 and the VM keeps billing."""
    running = {"endpoint"}

    class _Forgotten:
        target_endpoint = "endpoint"

        def stop(self, name: str) -> bool:
            return True

        def verify_absent(self, name: str) -> bool:
            return not running

        def _run(self, command: list[str], *, timeout: int) -> None:
            running.discard(command[-1])

    monkeypatch.setattr(a02_execution, "_colab_python", lambda: "python")
    ledger = Ledger(tmp_path / "ledger.jsonl")
    machine: Any = _Forgotten()
    assert colab._teardown(machine, "name", tmp_path, ledger)
    assert not running and ledger.of("teardown")[0]["absent"]

    receipt = tmp_path / "receipt.json"
    calls: list[list[str]] = []

    def fired(name: str, path: Path) -> None:
        state = {"phase": "VERIFY_RETURNED", "target_endpoint": "endpoint", "target_absent": False}
        path.write_text(json.dumps(state))

    monkeypatch.setattr(a02_execution, "_watchdog", fired)
    monkeypatch.setattr(colab, "_colab_read", lambda command, **_: calls.append(command))
    monkeypatch.setattr(colab, "watchdog_extra_rounds", lambda *_: calls.append(["rounds"]))
    monkeypatch.setattr(a02_execution, "_run", a02_execution._run)
    monkeypatch.setattr(a02_execution, "MAX_SESSION_SECONDS", 900)
    colab._watchdog("name", receipt, 1200)
    assert calls[0][-1] == "endpoint" and calls[1] == ["rounds"]


def test_lagging_inventory_does_not_burn_an_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    ready = {**IDLE, "active_assignment_count": 1, "usage_rate_cu_per_hour": 1.32}
    reads: list[Any] = [RuntimeError("counts disagree"), IDLE, ready]

    def snapshot() -> dict[str, Any]:
        value = reads.pop(0)
        if isinstance(value, Exception):
            raise value
        return dict(value)

    monkeypatch.setattr(colab, "_snapshot", snapshot)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    assert colab._snapshot_after_new() == ready


def test_checkpoint_parts_must_reassemble_exactly(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    live = tmp_path / "live/selection.0"
    live.mkdir(parents=True)
    raw = b"adapter tensors"
    manifest = {"parts": ["checkpoint.part000", "checkpoint.part001"], "sha256": pilot._sha(raw)}
    (live / "checkpoint.json").write_text(json.dumps(manifest))
    (live / "checkpoint.part000").write_bytes(raw[:5])
    colab._collect(tmp_path, ledger, "selection", 0)
    assert not (tmp_path / "checkpoint.tar").exists()
    (live / "checkpoint.part001").write_bytes(b"other")
    with pytest.raises(ValueError, match="checkpoint parts"):
        colab._collect(tmp_path, ledger, "selection", 0)
    (live / "checkpoint.part001").write_bytes(raw[5:])
    colab._collect(tmp_path, ledger, "selection", 0)
    assert colab._artifact(tmp_path, "checkpoint.tar", ledger) == raw


def test_gate_hold_ends_on_review_release_or_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    far = time.monotonic() + 10**5
    monkeypatch.setattr(colab, "HOLD_SECONDS", 0)
    assert not colab._wait_for_gate(tmp_path, "budget", "teacher", far)
    monkeypatch.setattr(colab, "HOLD_SECONDS", 60)
    (tmp_path / "budget-verdicts.json").write_bytes(b"{}")
    assert colab._wait_for_gate(tmp_path, "budget", "teacher", far)
    (tmp_path / "budget-release").touch()
    assert not colab._wait_for_gate(tmp_path, "budget", "teacher", far)
    (tmp_path / "budget-release").unlink()
    assert not colab._wait_for_gate(tmp_path, "budget", "teacher", time.monotonic())


def test_dispatch_requires_the_frozen_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "private"
    pilot.freeze(root)
    plan = pilot._sha((root / "plan.json").read_bytes())
    monkeypatch.setattr(subprocess, "check_output", lambda *_, **__: "")
    # A squash merge has another commit identity but the same bytes.
    monkeypatch.setattr(pilot, "source_head", lambda: "later commit")
    assert colab._authorized(root, plan, "owner")["batch"] == 16
    for path in ("registries/training_authority.json", "projects/reason/algebra.py"):
        monkeypatch.setattr(pilot, "changed_since", lambda _, path=path: {path})
        with pytest.raises(ValueError, match="frozen clean"):
            colab._authorized(root, plan, "owner")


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
