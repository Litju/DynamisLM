"""RES-1028: the B1 dispatch is frozen, prompt-only, capped and replayed fail-closed."""

from __future__ import annotations

import copy
import io
import json
import tarfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from projects.reason.conversation import recovery_colab as transport
from projects.reason.conversation import recovery_pilot as pilot
from projects.reason.conversation import worker
from projects.reason.pilot_run import Ledger
from projects.science import b1_remote as b1
from projects.science import b1_run, benchmark

HEAD = "0" * 40
T4 = {"name": "res1028-x", "endpoint": "e", "hardware": "T4"}
BALANCE = 400.0
IDLE: dict[str, Any] = {
    "balance": BALANCE,
    "usage_rate_cu_per_hour": 0.0,
    "active_assignment_count": 0,
    "active_sessions": [],
    "provider_assignments": [],
}


def _members(payload: bytes) -> dict[str, bytes]:
    with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
        return {
            m.name: archive.extractfile(m).read()  # type: ignore[union-attr]
            for m in archive.getmembers()
        }


def test_plan_counts_order_and_caps() -> None:
    plan = b1_run.manifest(HEAD)
    assert plan["counts"] == {"closed_book": 96, "retention": 24, "evidence": 38}
    assert (plan["budget"], plan["seed"], plan["allocations"]) == (4096, 1028, 1)
    assert (plan["max_seconds"], plan["cu_cap"], plan["purchases"]) == (5400, 2.0, False)
    assert plan["sampling"] == {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20}
    order = b1_run.order()
    assert len(order) == len(set(order)) == len(plan["prompts"]) == 158
    conditions = [k.split("/")[0] for k in order]
    assert conditions == sorted(conditions, key=b1.CONDITIONS.index)
    assert pilot._json(b1_run.manifest(HEAD)) == pilot._json(plan)
    # The frozen protocol stays proposed; authorization lives in the plan and the ledger.
    assert json.loads(b1_run.PROTOCOL.read_text())["status"] == "PROPOSED_NOT_AUTHORIZED"


def test_payload_carries_prompts_and_code_only() -> None:
    files = _members(b1_run._payload())
    assert set(files) == {
        *b1_run.PAYLOAD_FILES,
        "dispatch.json",
        *(f"{c}.jsonl" for c in b1.CONDITIONS),
    }
    b1.check_dispatch(json.loads(files["dispatch.json"]))
    bank = benchmark.load()
    hidden = [p for item in bank.items for p in (*item.key_points, *item.severe_errors)]
    for condition in b1.CONDITIONS:
        rows = [json.loads(line) for line in files[f"{condition}.jsonl"].splitlines()]
        assert rows == b1_run.requests()[condition]
        for row in rows:
            assert set(row) == {"id", "condition", "messages"}
            if condition != "evidence":
                assert not any(p in row["messages"][0]["content"] for p in hidden)
    assert b1_run._payload() == b1_run._payload()


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(seed=960),
        lambda d: d.update(budget=2048),
        lambda d: d.update(mission="RES-965"),
        lambda d: d.update(train=True),
        lambda d: d.update(conditions=["closed_book"]),
        lambda d: d.update(order="closed_book/B01a"),
    ],
)
def test_remote_refuses_any_other_session(change: Callable[[dict[str, Any]], Any]) -> None:
    request = json.loads(_members(b1_run._payload())["dispatch.json"])
    change(request)
    with pytest.raises(ValueError):
        b1.check_dispatch(request)


class Tokenizer:
    all_special_ids = (151643, 151644, 151645)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [151644] if "<|im_start|>" in text else [ord(c) for c in text]

    def apply_chat_template(self, messages: Any, **_: Any) -> list[int]:
        return [1] * (len(messages[0]["content"]) // 4 + 8)

    def decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
        return "x" * len(tokens)


def _row(**change: Any) -> dict[str, Any]:
    row = {"id": "B01a", "condition": "closed_book", "messages": [{"role": "user", "content": "Q"}]}
    return row | change


@pytest.mark.parametrize(
    "row",
    [
        _row(extra=1),
        _row(condition="evidence"),
        _row(messages=[{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}]),
        _row(messages=[{"role": "user", "content": "Q", "name": "n"}]),
        _row(messages=[{"role": "user", "content": " "}]),
        _row(messages=[{"role": "user", "content": "<|im_start|>"}]),
        _row(messages=[{"role": "user", "content": "q" * 4 * b1.PROMPT_LIMIT}]),
    ],
)
def test_remote_refuses_unregistered_prompts(row: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        b1.prompt_tokens(Tokenizer(), [row], "closed_book")


@pytest.mark.parametrize(
    ("reply", "stop", "finish", "tokens"),
    [
        ([5, 6, 151645], "chat_end", "eos", 3),
        ([5, 151643, 151643], "end_of_text", "eos", 2),
        ([5] * b1.BUDGET, "limit", "length", b1.BUDGET),
    ],
)
def test_reply_finish_follows_native_termination(
    reply: list[int], stop: str, finish: str, tokens: int
) -> None:
    record = b1.report(Tokenizer(), _row(), 7, reply, 20, 0.0)
    assert (record["stop"], record["finish"], record["tokens"]) == (stop, finish, tokens)
    assert (record["seed"], record["budget"], record["position"]) == (1028007, 4096, 7)


@pytest.mark.parametrize("reply", [[5, 151645, 9], [5, 6], [], [5] * (b1.BUDGET + 1)])
def test_reply_refuses_malformed_termination(reply: list[int]) -> None:
    with pytest.raises(ValueError):
        b1.report(Tokenizer(), _row(), 0, reply, 20, 0.0)


def test_watchdog_alone_keeps_the_cap_at_the_highest_accepted_rate() -> None:
    assert b1_run.WATCHDOG == 4500
    assert (b1_run.WATCHDOG + 5 * 60) * transport.MAX_RATE / 3600 <= b1_run.CU_CAP
    assert b1_run.STOP_WORK + b1_run.RELEASE_SECONDS == b1_run.WATCHDOG
    assert b1_run.manifest(HEAD)["watchdog"] == 4500


def test_work_is_bounded_by_time_and_planned_spend() -> None:
    for rate in (0.5, 1.32, 1.5):
        seconds = b1_run.work_seconds(rate)
        assert seconds <= b1_run.STOP_WORK
        assert (seconds + b1_run.RELEASE_SECONDS) * rate / 3600 <= b1_run.CU_PLAN
    for rate in (0.0, -1.0, 1.6):
        with pytest.raises(ValueError):
            b1_run.work_seconds(rate)


@pytest.mark.parametrize(
    "snapshot",
    [
        IDLE | {"active_assignment_count": 1},
        IDLE | {"usage_rate_cu_per_hour": 1.3},
        IDLE | {"provider_assignments": [{"endpoint": "e"}]},
        IDLE | {"balance": 1.9},
    ],
)
def test_dispatch_requires_an_idle_funded_account(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, snapshot: dict[str, Any]
) -> None:
    _offline(monkeypatch, snapshot)
    with pytest.raises(ValueError):
        b1_run.dispatch("x", tmp_path)
    assert not (tmp_path / "allocation").exists()


def test_dispatch_is_one_shot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _offline(monkeypatch, IDLE)
    (tmp_path / "allocation").mkdir()
    with pytest.raises(FileExistsError):
        b1_run.dispatch("x", tmp_path)


def _offline(monkeypatch: pytest.MonkeyPatch, snapshot: dict[str, Any]) -> None:
    def refuse(*_: Any, **__: Any) -> None:
        raise AssertionError("no Colab client may be created")

    monkeypatch.setattr(b1_run, "_outside_repository", lambda *_: None)
    monkeypatch.setattr(b1_run, "_clean", lambda: HEAD)
    monkeypatch.setattr(b1_run, "_check", lambda *_: b"")
    monkeypatch.setattr(transport, "_snapshot", lambda: snapshot)
    monkeypatch.setattr(b1_run, "ColabCLI", refuse)


def _output(condition: str, count: int | None = None) -> bytes:
    order = b1_run.order()
    rows = b1_run.requests()[condition][:count]
    lines = []
    for row in rows:
        position = order.index(b1.key(row))
        record = b1.report(Tokenizer(), row, position, [5, 151645], 30, 0.0)
        lines.append(json.dumps(record).encode() + b"\n")
    return b"".join(lines)


def _session(
    root: Path,
    *,
    outputs: dict[str, bytes] | None = None,
    spent: float = 1.2,
    hardware: str = "T4",
    authorization: str = b1_run.AUTHORIZATION,
    elapsed: float = 3500.0,
) -> str:
    plan = pilot._json(b1_run.manifest(HEAD))
    (root / "plan.json").write_bytes(plan)
    payload = b1_run._payload()
    (root / "dispatch.tar").write_bytes(payload)
    expected = b1_run._sha(plan)
    ledger = Ledger(root / "ledger.jsonl", atomic=True)
    name = "res1028-x"
    after = IDLE | {"balance": BALANCE - spent}
    active = IDLE | {
        "usage_rate_cu_per_hour": 1.32,
        "active_assignment_count": 1,
        "active_sessions": [T4 | {"hardware": hardware}],
    }
    ledger.append(
        "allocation", plan=expected, session=name, before=IDLE, authorization=authorization
    )
    ledger.append("assigned", session=name, receipt=active)
    ledger.append("dispatch", session=name, payload_sha256=b1_run._sha(payload), slots=158)
    ledger.append("collected", returncode=0, reason="exited")
    ledger.append("teardown", session=name, absent=True, receipt={})
    files = {
        "runtime.json": json.dumps({"device": "Tesla T4"}).encode(),
        "snapshot.json": json.dumps({"revision": worker.REVISION}).encode(),
        **(outputs if outputs is not None else {f"{c}.jsonl": _output(c) for c in b1.CONDITIONS}),
    }
    for filename, raw in sorted(files.items()):
        (root / filename).write_bytes(raw)
        ledger.append("artifact", name=filename, sha256=b1_run._sha(raw))
    ledger.append("released", session=name, verified=True, after=after, elapsed_seconds=elapsed)
    return expected


def test_replay_returns_scoring_replies(tmp_path: Path) -> None:
    result = b1_run.replay(tmp_path, _session(tmp_path))
    assert result["counts"] == {"closed_book": 96, "retention": 24, "evidence": 38}
    assert result["missing"] == []
    first = result["replies"][0]
    assert set(first) == {"id", "condition", "text", "finish", "tokens", "prompt_tokens"}
    assert first["finish"] in {"eos", "length"}


def test_capped_session_keeps_finished_slots_and_reports_missing(tmp_path: Path) -> None:
    torn = _output("closed_book", 10) + b'{"id": "B06a", "cond'
    expected = _session(tmp_path, outputs={"closed_book.jsonl": torn})
    result = b1_run.replay(tmp_path, expected)
    assert result["counts"] == {"closed_book": 10, "retention": 0, "evidence": 0}
    assert len(result["missing"]) == 148


@pytest.mark.parametrize(
    "options",
    [
        {"spent": 2.01},
        {"hardware": "A100"},
        {"authorization": "anything else"},
        {"elapsed": 5401.0},
        # 82 minutes at the observed 1.32 CU/h is 1.80 CU; 92 minutes would exceed the cap.
        {"elapsed": 5500.0, "spent": 0.5},
        {"elapsed": 0.0},
    ],
)
def test_replay_refuses_sessions_outside_the_envelope(
    tmp_path: Path, options: dict[str, Any]
) -> None:
    expected = _session(tmp_path, **options)
    with pytest.raises((ValueError, RuntimeError)):
        b1_run.replay(tmp_path, expected)


def _mutate_reply(change: Callable[[dict[str, Any]], Any]) -> bytes:
    lines = _output("closed_book").splitlines(keepends=True)
    row = json.loads(lines[3])
    change(row)
    lines[3] = json.dumps(row).encode() + b"\n"
    return b"".join(lines)


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(seed=r["seed"] + 1),
        lambda r: r.update(budget=2048),
        lambda r: r.update(position=r["position"] + 1),
        lambda r: r.update(prompt_sha256="0" * 64),
        lambda r: r.update(condition="evidence"),
        lambda r: r.update(id="ZZZ"),
        lambda r: r.update(finish="eos", stop="limit"),
        lambda r: r.update(stop="closing"),
        lambda r: r.update(tokens=b1.BUDGET + 1),
        lambda r: r.update(text=None),
    ],
)
def test_replay_refuses_replies_outside_the_dispatch(
    tmp_path: Path, change: Callable[[dict[str, Any]], Any]
) -> None:
    expected = _session(tmp_path, outputs={"closed_book.jsonl": _mutate_reply(change)})
    with pytest.raises(ValueError):
        b1_run.replay(tmp_path, expected)


def test_replay_refuses_duplicates_and_unbound_bytes(tmp_path: Path) -> None:
    doubled = _output("closed_book", 2) + _output("closed_book", 1)
    expected = _session(tmp_path, outputs={"closed_book.jsonl": doubled})
    with pytest.raises(ValueError):
        b1_run.replay(tmp_path, expected)
    other = tmp_path / "other"
    other.mkdir()
    expected = _session(other)
    (other / "evidence.jsonl").write_bytes(_output("evidence", 3))
    with pytest.raises(ValueError):
        b1_run.replay(other, expected)


def test_replay_refuses_a_changed_plan_or_payload(tmp_path: Path) -> None:
    expected = _session(tmp_path)
    plan = json.loads((tmp_path / "plan.json").read_text())
    altered = copy.deepcopy(plan) | {"cu_cap": 3.0}
    (tmp_path / "plan.json").write_bytes(pilot._json(altered))
    with pytest.raises(ValueError):
        b1_run.replay(tmp_path, expected)
    (tmp_path / "plan.json").write_bytes(pilot._json(plan))
    (tmp_path / "dispatch.tar").write_bytes(b"tampered")
    with pytest.raises(ValueError):
        b1_run.replay(tmp_path, expected)


def test_remote_generate_binds_slots_seeds_and_streams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    order = b1_run.order()
    rows = b1_run.requests()["retention"]
    seen: dict[str, Any] = {}

    def decode(model: Any, requests: list[Any], **options: Any) -> int:
        seen.update(options, seeds=[r.seed for r in requests], limits={r.limit for r in requests})
        for number, request in enumerate(reversed(requests)):
            request.reply = [5] * b1.BUDGET if number == 0 else [5, 6, 151645]
            assert options["finished"](request) is None
        return 1

    monkeypatch.setattr(b1, "decode", decode)
    output = tmp_path / "retention.jsonl"
    b1.generate(Tokenizer(), None, rows, output, condition="retention", order=order)
    written = [json.loads(line) for line in output.read_text().splitlines()]
    positions = [order.index(b1.key(row)) for row in rows]
    assert seen["seeds"] == [b1.row_seed(p) for p in positions]
    assert seen["limits"] == {b1.BUDGET}
    assert (seen["slots"], seen["stop_ids"]) == (16, (151645, 151643))
    assert {(r["id"], r["position"]) for r in written} == {
        (row["id"], p) for row, p in zip(rows, positions, strict=True)
    }
    assert [r["finish"] for r in written].count("length") == 1
    with pytest.raises(FileExistsError):
        b1.generate(Tokenizer(), None, rows, output, condition="retention", order=order)
    with pytest.raises(ValueError):
        b1.generate(Tokenizer(), None, rows, tmp_path / "x", condition="evidence", order=order)
    with pytest.raises(ValueError):
        b1.generate(Tokenizer(), None, rows, tmp_path / "y", condition="retention", order=order[:9])
