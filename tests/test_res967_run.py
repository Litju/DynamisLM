"""Adversarial synthetic tests for the RES-967 controller. No provider commands or weights."""

import io
import json
import tarfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
from projects.reason import decision_comparison as design
from projects.reason import decision_evaluation as evaluation
from projects.reason import decision_run as run
from projects.reason.conversation import recovery_colab as transport
from projects.reason.conversation import recovery_pilot as pilot
from projects.reason.conversation import worker
from projects.reason.pilot_run import Ledger

IDLE = dict(
    active_assignment_count=0,
    active_sessions=[],
    provider_assignments=[],
    usage_rate_cu_per_hour=0.0,
    balance=100.0,
)
type Row = dict[str, Any]


def _names(raw: bytes) -> dict[str, bytes]:
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        files = {}
        for item in archive:
            stream = archive.extractfile(item)
            assert stream is not None
            files[item.name] = stream.read()
        return files


def _checkpoint(**changes: Any) -> bytes:
    history = [dict(loss=1.0 - i / 400, grad_norm=0.5, step=i + 1) for i in range(288)]
    history[0]["grad_norm"] = float("nan")
    metrics = dict(
        rows=288, supervised_tokens=26904, longest_row=340, epochs=1, batch_size=1, updates=288,
        skipped_updates=1, seconds=1.0, adapter_sha256="a" * 64, history=history,
    ) | changes  # fmt: skip
    config = dict(r=16, lora_alpha=32, lora_dropout=0.05)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, document in (("metrics.json", metrics), ("adapter_config.json", config)):
            data = json.dumps(document).encode()
            info = tarfile.TarInfo(f"adapter/{name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _reply(job: pilot.Job, d: Any, position: int) -> Row:
    number = d.case.item.numbers[0]
    return dict(
        id=d.case.id, label=job.name, seed=960, budget=4096, position=position,
        prompt_sha256=pilot._sha(d.case.item.prompt.encode()),
        text=f"{number.value:g} {number.unit}\n{d.decision.statement}", complete=True,
        work_stop="chat_end", final_stop=None, work_tokens=9, final_tokens=0,
        job_started=1.0, job_seconds=2.0,
    )  # fmt: skip


def _stage(root: Path, stage: str, payload: bytes, checkpoint: bytes, **released: Any) -> None:
    """A complete synthetic session for one stage."""
    directory = root / stage
    directory.mkdir(parents=True)
    expected = pilot._sha((root / "plan.json").read_bytes())
    ledger = Ledger(directory / "ledger.jsonl")
    active = IDLE | dict(
        active_assignment_count=1,
        active_sessions=[dict(name="s", hardware="T4")],
        usage_rate_cu_per_hour=1.3,
    )
    ledger.append(
        "allocation",
        plan=expected,
        stage=stage,
        session="s",
        before=IDLE,
        seconds=3600,
        started=time.time(),
    )
    ledger.append("assigned", session="s", receipt=active)
    ledger.append("dispatch", session="s", payload_sha256=pilot._sha(payload))
    ledger.append("teardown", session="s", absent=True)
    (directory / "dispatch.tar").write_bytes(payload)
    (directory / "live").mkdir()
    release = dict(verified=True, after=IDLE | dict(balance=99.5), elapsed_seconds=1800.0)
    ledger.append("released", session="s", **(release | released))
    files = {
        "runtime.json": b'{"device": "Tesla T4"}',
        "snapshot.json": json.dumps(dict(revision=worker.REVISION)).encode(),
        "adapter.json": json.dumps(dict(adapter_sha256="a" * 64, max_logit_shift=1)).encode(),
    }
    for job in run.jobs(stage):
        files[job.name + ".jsonl"] = b"".join(
            pilot._json(_reply(job, d, i)) for i, d in enumerate(run.cases(stage))
        )
    if stage == "selection":
        files["checkpoint.tar"] = checkpoint
    for name, raw in files.items():
        (directory / name).write_bytes(raw)
        ledger.append("artifact", name=name, sha256=pilot._sha(raw))


def _review(root: Path, stage: str, expected: str, fail: set[tuple[str, str]]) -> Path:
    slots = run.replay(root, stage, expected)
    known = {d.case.id: d for d in run.cases(stage)}
    reviews = {}
    for s in slots:
        d = known[s["id"]]
        p = evaluation.packet(s, d)
        axes = dict.fromkeys(evaluation.AXES, "pass")
        if (s["arm"], s["id"]) in fail:
            axes["claim"] = "fail"
        text = p["text"]
        quote = text.split("\n")[0]
        reviews[p["key"]] = dict(
            binding=p["binding"], reviewer="synthetic", reason="fixture", severe=False,
            ambiguous=False, axes=axes, spans=[dict(quote=quote, start=0)],
            number=dict(quote=quote, start=0, context=text, context_start=0),
        )  # fmt: skip
    path = root / stage / "reviews.json"
    path.write_bytes(pilot._json(reviews))
    return path


@pytest.fixture
def root(tmp_path: Path) -> Path:
    references = {s: pilot._sha(pilot._json([asdict(d) for d in run.cases(s)])) for s in run.STAGES}
    (tmp_path / "plan.json").write_bytes(
        pilot._json(
            dict(source="f", references=references, selection_payload_sha256=pilot._sha(b"screen"))
        )
    )
    checkpoint = _checkpoint()
    _stage(tmp_path, "selection", b"screen", checkpoint)
    _stage(tmp_path, "comparison", run.payload("comparison", None, checkpoint), checkpoint)
    return tmp_path


def _expected(root: Path) -> str:
    return pilot._sha((root / "plan.json").read_bytes())


def test_payloads_carry_identical_questions_and_no_references() -> None:
    screen = _names(run.payload("selection", b"TRAIN", None))
    final = _names(run.payload("comparison", None, b"ADAPTER"))
    assert screen["train.jsonl"] == b"TRAIN" and "checkpoint.tar" not in screen
    assert final["checkpoint.tar"] == b"ADAPTER" and "train.jsonl" not in final
    for stage, files in (("selection", screen), ("comparison", final)):
        assert files["A.jsonl"] == files["C.jsonl"]
        prompts = [json.loads(line) for line in files["A.jsonl"].splitlines()]
        assert prompts == [d.case.visible() for d in run.cases(stage)]
        request = json.loads(files["dispatch.json"])
        assert request["order"] == [p["id"] for p in prompts]
        assert [(j["name"], j["adapter"]) for j in request["jobs"]] == [("A", False), ("C", True)]
        assert {(j["seed"], j["budget"], j["targeted"]) for j in request["jobs"]} == {
            (960, 4096, False)
        }
        everything = b"".join(files.values()).decode()
        for d in run.cases(stage):
            assert d.case.item.solution not in everything and d.decision.statement not in everything
    assert json.loads(final["dispatch.json"])["checkpoint_sha256"] == pilot._sha(b"ADAPTER")
    for bad in (
        ("selection", None, b"ADAPTER"),
        ("comparison", b"TRAIN", None),
        ("selection", b"TRAIN", b"ADAPTER"),
        ("comparison", None, None),
    ):
        with pytest.raises(ValueError, match="screening trains"):
            run.payload(*bad)


def test_two_windows_always_fit_the_owner_envelope(tmp_path: Path) -> None:
    assert run.MAX_SECONDS == 7800 and run.MAX_CU == 3.25 and len(run.STAGES) == 2
    assert run.MAX_SECONDS * transport.MAX_RATE / 3600 <= run.MAX_CU
    first = run._window(tmp_path, IDLE)
    assert first == 3600
    (tmp_path / "selection").mkdir()
    ledger = Ledger(tmp_path / "selection/ledger.jsonl")
    ledger.append("allocation", before=IDLE)
    slow = float(first + run.TEARDOWN)
    ledger.append("released", verified=True, after=IDLE, elapsed_seconds=slow)
    second = run._window(tmp_path, IDLE)
    assert slow + second + run.TEARDOWN <= run.MAX_SECONDS
    # An unexpected balance drop is charged even when the clock alone would allow the stage.
    with pytest.raises(ValueError, match="remaining envelope"):
        run._window(tmp_path, IDLE | dict(balance=0.9))
    for busy in (dict(active_assignment_count=1), dict(usage_rate_cu_per_hour=1.3)):
        with pytest.raises(ValueError, match="idle"):
            run._window(tmp_path, IDLE | busy)
    ledger.append("released", verified=False, after=None, elapsed_seconds=slow)
    with pytest.raises(ValueError):
        run._window(tmp_path, IDLE)


def test_dispatch_refuses_unreviewed_source_plan_and_order(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*_: Any) -> None:
        raise AssertionError("a provider call was reached")

    monkeypatch.setattr(run, "RUN", root)
    monkeypatch.setattr(transport, "_snapshot", forbidden)
    monkeypatch.setattr(run, "ColabCLI", forbidden)
    expected, grant = _expected(root), root / "grant.json"
    with pytest.raises(ValueError, match="reviewed plan"):
        run.dispatch("selection", "0" * 64, root, grant)
    monkeypatch.setattr(run, "_clean", lambda: "another commit")
    with pytest.raises(ValueError, match="clean reviewed source"):
        run.dispatch("selection", expected, root, grant)
    monkeypatch.setattr(run, "_clean", lambda: "f")
    (root / "selection/ledger.jsonl").unlink()
    with pytest.raises(ValueError, match="registered order"):
        run.dispatch("comparison", expected, root, grant)


def test_a_used_stage_cannot_be_dispatched_again(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run, "RUN", root)
    monkeypatch.setattr(run, "_clean", lambda: "f")
    monkeypatch.setattr(run, "_stage_payload", lambda *_: b"")
    monkeypatch.setattr(run, "_window", lambda *_: 3600)
    monkeypatch.setattr(transport, "_snapshot", lambda: IDLE)
    for stage in run.STAGES:
        with pytest.raises(FileExistsError):
            run.dispatch(stage, _expected(root), root, root / "grant.json")


def test_comparison_needs_the_reviewed_screen(root: Path) -> None:
    expected, plan = _expected(root), json.loads((root / "plan.json").read_bytes())
    ids = [d.case.id for d in run.cases("selection")]

    def send() -> bytes:
        return run._stage_payload(root, "comparison", plan, expected, root, root)

    with pytest.raises(ValueError, match="regular experiment artifact"):
        send()
    path = _review(root, "selection", expected, {("C", i) for i in ids[:4]})
    complete = path.read_bytes()
    reviews = json.loads(complete)
    reviews.pop(next(iter(reviews)))
    path.write_bytes(pilot._json(reviews))
    with pytest.raises(ValueError, match="screen did not pass"):
        send()
    assert not (root / "selection/decision.json").exists()
    path.write_bytes(complete)
    assert _names(send())["checkpoint.tar"] == (root / "selection/checkpoint.tar").read_bytes()


def test_a_failed_screen_is_final(root: Path) -> None:
    expected, plan = _expected(root), json.loads((root / "plan.json").read_bytes())
    ids = [d.case.id for d in run.cases("selection")]
    _review(root, "selection", expected, {("C", i) for i in ids[:5]})
    with pytest.raises(ValueError, match="screen did not pass"):
        run._stage_payload(root, "comparison", plan, expected, root, root)
    _review(root, "selection", expected, set())
    with pytest.raises(ValueError, match="immutable experiment artifact"):
        run._stage_payload(root, "comparison", plan, expected, root, root)


def test_report_counts_pairs_retention_and_missing_grades(root: Path) -> None:
    expected = _expected(root)
    ids = [d.case.id for d in run.cases("comparison")]
    path = _review(root, "comparison", expected, {("A", i) for i in ids[:20]})
    result = run.evaluate(root, "comparison", expected, path)
    assert result["disposition"]["advance"] is True
    assert result["arms"]["A"]["joint"] == [28, 28] and result["arms"]["C"]["joint"] == [48, 48]
    assert result["arms"]["C"]["retention"] == [12, 12]
    assert result["arms"]["C"]["joint_pairs"] == [24, 24]
    assert result["arms"]["A"]["decision"] == [48, 48]
    ungraded = run.evaluate(root, "comparison", expected, None)
    assert ungraded["disposition"]["advance"] is False
    assert ungraded["arms"]["C"]["joint"] == [0, 48]
    path.write_bytes(pilot._json(dict(unknown={})))
    with pytest.raises(ValueError, match="unknown review key"):
        run.evaluate(root, "comparison", expected, path)


def test_replay_rejects_altered_outputs_and_adapters(root: Path) -> None:
    expected = _expected(root)
    assert len(run.replay(root, "selection", expected)) == 16
    assert len(run.replay(root, "comparison", expected)) == 96
    output = root / "comparison/C.jsonl"
    original = output.read_bytes()
    output.write_bytes(original.replace(b"chat_end", b"end_of_text", 1))
    with pytest.raises(ValueError, match="artifact identity"):
        run.replay(root, "comparison", expected)
    output.write_bytes(original)
    (root / "selection/checkpoint.tar").write_bytes(_checkpoint(seconds=2.0))
    with pytest.raises(ValueError, match="screened checkpoint"):
        run.replay(root, "comparison", expected)


@pytest.mark.parametrize(
    "changes",
    [
        dict(updates=287),
        dict(rows=287),
        dict(supervised_tokens=26903),
        dict(epochs=2),
        dict(adapter_sha256="b" * 64),
        dict(skipped_updates=0),
    ],
)
def test_training_receipt_must_match_the_recipe(tmp_path: Path, changes: Row) -> None:
    (tmp_path / "plan.json").write_bytes(b"{}")
    _stage(tmp_path, "selection", b"", _checkpoint(**changes))
    with pytest.raises(ValueError, match="registered recipe"):
        run.checkpoint_receipt(tmp_path)


def test_training_receipt_reports_loss_and_gradient_health(root: Path) -> None:
    receipt = run.checkpoint_receipt(root)
    assert receipt["applied_updates"] == 287 and receipt["skipped_updates"] == 1
    assert receipt["mean_loss"]["last_third"] < receipt["mean_loss"]["first_third"]


def test_frozen_inputs_reject_any_drift(tmp_path: Path) -> None:
    (tmp_path / "training-plan.json").write_bytes(
        pilot._json(dict(artifacts={"train.jsonl": run.TRAIN_SHA256}, runtime_source={}))
    )
    (tmp_path / "train.jsonl").write_bytes(b"")
    with pytest.raises((ValueError, KeyError)):
        run.frozen(tmp_path)
    assert pilot._sha(pilot._json(design.proposal())) == run.DESIGN_SHA256


def _lines(path: Path, keep: set[str]) -> None:
    """Rebuild a valid chain that ends where a killed controller stopped."""
    records = Ledger(path).records
    path.unlink()
    ledger = Ledger(path)
    for r in records:
        if r["kind"] in keep:
            ledger.append(**{k: v for k, v in r.items() if k not in {"seq", "prev"}})


def test_a_dead_controller_is_reconciled_only_when_idle(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run, "RUN", root)
    monkeypatch.setattr(run, "SETTLE_SECONDS", 0)
    expected, directory = _expected(root), root / "selection"
    for name in ("A.jsonl", "runtime.json", "snapshot.json"):
        (directory / name).rename(directory / "live" / name)
    (directory / "C.jsonl").unlink()
    _lines(directory / "ledger.jsonl", {"allocation", "assigned", "dispatch"})
    with pytest.raises(ValueError, match="reconcile"):
        run._charged(root)
    lagging = IDLE | dict(usage_rate_cu_per_hour=1.32)
    monkeypatch.setattr(transport, "_settled_snapshot", lambda: lagging)
    with pytest.raises(ValueError, match="not verifiably idle"):
        run.reconcile("selection", expected)
    monkeypatch.setattr(transport, "_settled_snapshot", lambda: IDLE | dict(balance=99.0))
    run.reconcile("selection", expected)
    slots = run.replay(root, "selection", expected)
    assert sum(bool(s["output"]) for s in slots) == 8
    assert run._charged(root)[0] >= 3600 + run.TEARDOWN


def test_a_failed_billing_read_can_be_settled_later(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run, "RUN", root)
    path = root / "comparison/ledger.jsonl"
    records = Ledger(path).records
    path.unlink()
    ledger = Ledger(path)
    for r in records:
        fields = {k: v for k, v in r.items() if k not in {"seq", "prev"}}
        ledger.append(**(fields | (dict(after=None) if r["kind"] == "released" else {})))
    with pytest.raises(ValueError, match="run reconcile"):
        run.replay(root, "comparison", _expected(root))
    monkeypatch.setattr(transport, "_settled_snapshot", lambda: IDLE)
    run.reconcile("comparison", _expected(root))
    assert len(run.replay(root, "comparison", _expected(root))) == 96


def test_partial_comparison_keeps_missing_slots(root: Path) -> None:
    directory = root / "comparison"
    records = [r for r in Ledger(directory / "ledger.jsonl").records]
    (directory / "ledger.jsonl").unlink()
    ledger = Ledger(directory / "ledger.jsonl")
    for r in records:
        if r.get("name") not in {"C.jsonl", "adapter.json"}:
            ledger.append(**{k: v for k, v in r.items() if k not in {"seq", "prev"}})
    for name in ("C.jsonl", "adapter.json"):
        (directory / name).unlink()
    result = run.evaluate(root, "comparison", _expected(root), None)
    assert result["arms"]["C"]["complete"] == 0 and result["arms"]["C"]["joint"] == [0, 48]
    assert result["disposition"]["advance"] is False


def test_settle_waits_for_a_zero_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    reads = iter([None, IDLE | dict(usage_rate_cu_per_hour=1.32), IDLE])
    monkeypatch.setattr(run, "SETTLE_SECONDS", 0)
    monkeypatch.setattr(transport, "_settled_snapshot", lambda: next(reads))
    assert run._settle() == IDLE


def test_interrupted_dispatch_still_releases_and_retains(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil
    import signal

    shutil.rmtree(root / "selection")
    shutil.rmtree(root / "comparison")
    events: list[str] = []

    class Client:
        def start_watchdog(self, *_: Any) -> str:
            return "watchdog"

        def watchdog_alive(self, _: Any) -> bool:
            return True

        def finish_watchdog(self, _: Any, absent: bool) -> None:
            events.append(f"watchdog {absent}")

    def follow(_cli: Any, _name: str, _stage: str, live: Path, *_: Any) -> Row:
        (live / "worker.log").write_text("partial")
        signal.raise_signal(signal.SIGTERM)
        return {}

    def teardown(_cli: Any, name: str, _watch: Path, ledger: Ledger) -> bool:
        events.append("teardown")
        ledger.append("teardown", session=name, absent=True)
        return True

    monkeypatch.setattr(run, "RUN", root)
    monkeypatch.setattr(run, "ColabCLI", Client)
    clock = iter([1000.0])
    monkeypatch.setattr(time, "time", lambda: next(clock, 4000.0))
    monkeypatch.setattr(run, "_clean", lambda: "f")
    monkeypatch.setattr(run, "_stage_payload", lambda *_: b"screen")
    for name, value in dict(
        _snapshot=lambda: IDLE, _settled_snapshot=lambda: IDLE, _follow=follow,
        _teardown=teardown, _verify_allocation=lambda *_: None, _start=lambda *_: None,
    ).items():  # fmt: skip
        monkeypatch.setattr(transport, name, value)
    previous = [signal.getsignal(n) for n in (signal.SIGTERM, signal.SIGHUP)]
    try:
        with pytest.raises(KeyboardInterrupt):
            run.dispatch("selection", _expected(root), root, root / "grant.json")
    finally:
        for number, handler in zip((signal.SIGTERM, signal.SIGHUP), previous, strict=True):
            signal.signal(number, handler)
    ledger = Ledger(root / "selection/ledger.jsonl")
    assert events == ["teardown", "watchdog True"]
    assert ledger.of("released")[0]["elapsed_seconds"] == 3000
    assert ledger.of("released", verified=True) and ledger.of("artifact", name="worker.log")


def _unverified(path: Path, started: float) -> None:
    records = Ledger(path).records
    path.unlink()
    ledger = Ledger(path)
    for r in records:
        fields = {k: v for k, v in r.items() if k not in {"seq", "prev"}}
        if r["kind"] == "allocation":
            fields["started"] = started
        if r["kind"] == "teardown":
            fields["absent"] = False
        if r["kind"] == "released":
            fields |= dict(verified=False, after=None, elapsed_seconds=3600.0)
        ledger.append(**fields)


def test_an_unverified_release_is_charged_until_the_idle_proof(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run, "RUN", root)
    monkeypatch.setattr(transport, "_settled_snapshot", lambda: IDLE)
    expected, path = _expected(root), root / "selection/ledger.jsonl"
    _unverified(path, time.time() - 7000)
    run.reconcile("selection", expected)
    assert run._charged(root)[0] >= 7000
    with pytest.raises(ValueError, match="envelope"):
        run._window(root, IDLE)
    assert len(run.replay(root, "selection", expected)) == 16


def test_reconcile_is_idempotent_and_keeps_grades(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run, "RUN", root)
    expected = _expected(root)
    review = _review(root, "selection", expected, set())
    first = run.evaluate(root, "selection", expected, review)
    monkeypatch.setattr(transport, "_settled_snapshot", lambda: IDLE | dict(balance=1.0))
    run.reconcile("selection", expected)
    assert run.evaluate(root, "selection", expected, review) == first


def test_reconcile_and_dispatch_exclude_each_other(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run, "RUN", root)
    before = (root / "selection/ledger.jsonl").read_bytes()
    with run._exclusive():
        with pytest.raises(ValueError, match="another controller"):
            run.reconcile("selection", _expected(root))
        with pytest.raises(ValueError, match="another controller"):
            run.dispatch("selection", _expected(root), root, root)
    assert (root / "selection/ledger.jsonl").read_bytes() == before


def test_grading_alone_seals_a_failed_screen(root: Path) -> None:
    expected = _expected(root)
    ids = [d.case.id for d in run.cases("selection")]
    failed = _review(root, "selection", expected, {("C", i) for i in ids[:5]})
    outcome = run.evaluate(root, "selection", expected, failed)
    assert outcome["disposition"]["advance"] is False
    passed = _review(root, "selection", expected, set())
    with pytest.raises(ValueError, match="immutable experiment artifact"):
        run.evaluate(root, "selection", expected, passed)


def test_an_ignored_hangup_stays_ignored(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import signal

    monkeypatch.setattr(run, "RUN", root)
    monkeypatch.setattr(run, "_clean", lambda: "f")
    previous = [signal.getsignal(n) for n in (signal.SIGTERM, signal.SIGHUP)]
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    def stop(*_: Any) -> bytes:
        raise RuntimeError("reached")

    monkeypatch.setattr(run, "_stage_payload", stop)
    try:
        with pytest.raises(RuntimeError, match="reached"):
            run.dispatch("selection", _expected(root), root, root)
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
        assert signal.getsignal(signal.SIGTERM) == run._interrupted
    finally:
        for number, handler in zip((signal.SIGTERM, signal.SIGHUP), previous, strict=True):
            signal.signal(number, handler)


def test_grading_waits_for_complete_retention(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run, "RUN", root)
    expected = _expected(root)
    (root / "selection/live/worker.log").write_text("late")
    with pytest.raises(ValueError, match="not all retained"):
        run.evaluate(root, "selection", expected, None)
    run.reconcile("selection", expected)
    assert run.evaluate(root, "selection", expected, None)["arms"]["C"]["complete"] == 8
