"""End-to-end public C09 engineering fixtures."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from projects.reason import experiment, experiment_plan, sft, supervision
from projects.reason.__main__ import main
from projects.reason.evaluation import public_cases
from projects.reason.experiment import Assets, finish, generate
from projects.reason.experiment_ledger import close_session, init, open_ledger
from projects.reason.experiment_plan import PINNED, ROOT, prepare_plan
from projects.reason.gguf_profile import PRIMARY_PROFILE
from scripts.test_shards import ROOT as SHARD_ROOT
from scripts.test_shards import partition

from test_res942_reason_sft import TinyTokenizer


def _cli(stage: str, root: Path, identity: str, *extra: str) -> list[str]:
    return [stage, "--experiment", str(root), "--manifest-sha256", identity, *extra]


def _prepare(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> tuple[Path, str]:
    root = tmp_path / "run"
    assert main(["prepare", "--fixture", "--output", str(root)]) == 0
    identity = capsys.readouterr().out.strip()
    assert identity.startswith("sha256:")
    return root, identity


def test_cli_backed_experiment_replay_and_plan_drift(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, identity = _prepare(tmp_path, capsys)
    assert main(_cli("generate", root, identity, "--session-seconds", "30", "--limit", "4")) == 0
    assert json.loads(capsys.readouterr().out)["terminal"] == 4
    with pytest.raises(ValueError, match="incomplete"):
        finish(root, identity, stage="verify")
    with closing(sqlite3.connect(root / "ledger.sqlite3")) as db:
        timing = db.execute("SELECT charged,close_sha256 FROM sessions WHERE id=1").fetchone()
        with db:
            db.execute("UPDATE sessions SET charged=0 WHERE id=1")
        with pytest.raises(ValueError, match="session close receipt"):
            generate(root, identity, session_seconds=30)
        # Emulate a crash after the close receipt but before the SQLite close transaction.
        with db:
            db.execute(
                "UPDATE sessions SET disposition=NULL,charged=NULL,close_sha256=NULL WHERE id=1"
            )
    assert main(_cli("generate", root, identity, "--session-seconds", "30")) == 0
    with closing(sqlite3.connect(root / "ledger.sqlite3")) as db:
        assert (
            db.execute("SELECT charged,close_sha256 FROM sessions WHERE id=1").fetchone() == timing
        )
    progress = json.loads(capsys.readouterr().out)
    assert progress["terminal"] == progress["planned"] == 20
    assert progress["generation_dispatches_charged"] == 20
    assert generate(root, identity, session_seconds=30) == progress
    assert main(_cli("verify", root, identity)) == 0
    proof = json.loads((root / "verified.json").read_bytes())
    assert len(proof["attempts"]) == 20 and proof["wall_ceiling_met"]
    assert some_dispatches(root) == 20
    capsys.readouterr()
    assert main(_cli("score", root, identity)) == 0
    score_digest = capsys.readouterr().out.strip()
    assert main(_cli("replay", root, identity)) == 0
    assert capsys.readouterr().out.strip() == score_digest
    output = json.loads((root / "scores.json").read_bytes())["payload"]
    assert output["backend"] == experiment_plan.SCRIPTED
    reports = output["pairs"]
    assert reports[0]["scores"]["joint_scientific_correctness_treatment"]["successes"] == 5
    assert reports[1]["scores"]["joint_scientific_correctness_control"]["denominator"] == 0
    assert reports[2]["treatments"][1]["arm"] == "oracle"
    assert reports[2]["resources"][1][1]["tool_executions"] == 5
    with pytest.raises(ValueError, match="closed"):
        generate(root, identity, session_seconds=30)
    with pytest.raises(ValueError, match="retained"):
        finish(root, "sha256:" + "0" * 64, stage="replay")
    with monkeypatch.context() as patch:
        patch.setattr(experiment_plan, "_runtime", lambda: ("profile drift fixture",))
        with pytest.raises(ValueError, match="runtime"):
            finish(root, identity, stage="replay")
    (root / "scores.json").write_text("{}")
    with pytest.raises(ValueError, match="score replay differs"):
        finish(root, identity, stage="replay")


def some_dispatches(root: Path) -> int:
    with closing(sqlite3.connect(root / "ledger.sqlite3")) as db:
        return int(db.execute("SELECT count(*) FROM dispatches").fetchone()[0])


def test_hard_stop_after_dispatch_keeps_completed_attempt_and_charges_uncertain_generation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, identity = _prepare(tmp_path, capsys)
    generate(root, identity, session_seconds=30, limit=1)
    script = """
import os
import sys
from pathlib import Path
from projects.reason import experiment
def off(*args, **kwargs):
    os._exit(79)
experiment.ScriptedEngine.generate = off
experiment.generate(Path(sys.argv[1]), sys.argv[2], session_seconds=30, limit=1)
"""
    stopped = subprocess.run(
        [sys.executable, "-c", script, str(root), identity],
        cwd=ROOT,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    assert stopped.returncode == 79
    with pytest.raises(ValueError, match="recovery"):
        finish(root, identity, stage="verify")
    with closing(sqlite3.connect(root / "ledger.sqlite3")) as db:
        first = db.execute("SELECT record FROM attempts WHERE slot=0").fetchone()[0]
        raw = db.execute("SELECT request FROM dispatches WHERE slot=1").fetchone()[0]
        request = json.loads(raw)
        with db:
            db.execute("UPDATE sessions SET reserved=0.1 WHERE disposition IS NULL")
        with pytest.raises(ValueError, match="session reservation"):
            generate(root, identity, session_seconds=30)
        request["payload"]["cap"] = 1
        with db:
            db.execute("UPDATE sessions SET reserved=30 WHERE disposition IS NULL")
            db.execute(
                "UPDATE dispatches SET request=? WHERE slot=1", (supervision._json(request),)
            )
        with pytest.raises(ValueError, match="frozen token reservation"):
            generate(root, identity, session_seconds=30)
        with db:
            db.execute("UPDATE dispatches SET request=? WHERE slot=1", (raw,))
    result = generate(root, identity, session_seconds=30)
    assert result["terminal"] == result["planned"] == 20
    assert result["interrupted_sessions"] == 1
    assert result["dispatches_without_completion"] == 1
    assert result["generation_dispatches_charged"] == 19
    assert result["wall_seconds_charged"] >= 30
    with closing(sqlite3.connect(root / "ledger.sqlite3")) as db:
        assert list(db.execute("SELECT slot,disposition FROM attempts ORDER BY slot")) == [
            (index, "interrupted" if index == 1 else "completed") for index in range(20)
        ]
        assert db.execute("SELECT record FROM attempts WHERE slot=0").fetchone()[0] == first
    finish(root, identity, stage="verify")
    proof = json.loads((root / "verified.json").read_bytes())
    assert proof["attempts"][1] == [1, "interrupted", None]
    finish(root, identity, stage="score")
    report = json.loads((root / "scores.json").read_bytes())["payload"]["pairs"][0]["scores"]
    denominator = report["joint_scientific_correctness_treatment"]
    assert denominator["denominator"] == 5 and denominator["successes"] == 4
    assert finish(root, identity, stage="replay") == finish(root, identity, stage="score")


def test_dispatch_tampering_and_concurrent_writer_fail_closed(tmp_path: Path) -> None:
    root = tmp_path / "run"
    identity = init(root, prepare_plan(None))
    with open_ledger(root, identity), pytest.raises(ValueError, match="already open"):
        generate(root, identity, session_seconds=30)
    generate(root, identity, session_seconds=30)
    with closing(sqlite3.connect(root / "ledger.sqlite3")) as db, db:
        raw = db.execute("SELECT request FROM dispatches WHERE slot=0 AND turn=1").fetchone()[0]
        wire = json.loads(raw)
        wire["payload"]["prompt"] += "fixture drift"
        db.execute(
            "UPDATE dispatches SET request=? WHERE slot=0 AND turn=1", (supervision._json(wire),)
        )
    with pytest.raises(ValueError, match="differs from its durable dispatch"):
        finish(root, identity, stage="verify")


def test_measured_overrun_preserves_verification_and_blocks_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "run"
    plan = prepare_plan(None)
    identity = init(root, plan)
    monkeypatch.setattr(
        experiment,
        "close_session",
        lambda directory, db, manifest, session, _measured: close_session(
            directory, db, manifest, session, plan.max_seconds + 1
        ),
    )
    generate(root, identity)
    finish(root, identity, stage="verify")
    proof = json.loads((root / "verified.json").read_bytes())
    assert proof["wall_ceiling_met"] is False
    assert proof["session_ceiling_met"] is False
    with pytest.raises(ValueError, match="frozen wall-time ceiling"):
        finish(root, identity, stage="score")
    assert not (root / "scores.json").exists()


def test_pinned_run_requires_approval_and_exact_artifacts_before_model_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(experiment_plan, "_source", lambda: ("fixture-checkout", None))
    plan = prepare_plan(
        json.dumps(
            {
                "backend": PINNED,
                "authorization": "engineering probe",
                "case_ids": [public_cases()[0].task.id],
                "treatments": [
                    {
                        "label": "direct",
                        "arm": "direct",
                        "budget": {"max_seconds": 2, "max_generations": 1},
                    },
                    {"label": "control", "arm": "conventional"},
                ],
                "pairs": [["control", "direct"]],
                "max_generations": 1,
                "max_seconds": 60,
                "session_seconds": 30,
            }
        )
    )
    root = tmp_path / "pinned"
    identity = init(root, plan)
    with pytest.raises(PermissionError, match="owner approval"):
        generate(root, identity, session_seconds=30)
    assert some_dispatches(root) == 0
    weights, binary = tmp_path / "weights", tmp_path / "binary"
    weights.write_bytes(b"fixture bytes")
    binary.write_bytes(b"unused fixture executable")
    with pytest.raises(ValueError, match="drift"):
        generate(
            root,
            identity,
            session_seconds=30,
            authorization=plan.authorization,
            assets=Assets(tmp_path / "unused", weights, binary),
        )
    assert some_dispatches(root) == 0


def _training_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arm: sft.SupervisionArm
) -> tuple[list[str], Path]:
    bundle = tmp_path / "bundle"
    output = tmp_path / "training"
    grant = tmp_path / "grant.json"
    grant.write_bytes(b"{}")
    # Exercise C04 build and publication with its public engineering tokenizer counter.
    monkeypatch.setattr(supervision, "_tokenizer", lambda _: (len, {"fixture": True}))
    assert (
        main(
            [
                "prepare-supervision",
                "--output",
                str(bundle),
                "--tokenizer",
                str(tmp_path / "unused"),
            ]
        )
        == 0
    )
    assert not (bundle / "qualification").exists()
    return [
        "train",
        "--bundle",
        str(bundle),
        "--output",
        str(output),
        "--native",
        str(tmp_path / "unused"),
        "--grant",
        str(grant),
        "--arm",
        arm.value,
    ], output


def test_train_cli_is_denied_by_live_rights_before_loading_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args, output = _training_args(tmp_path, monkeypatch, sft.SupervisionArm.WORKED)
    monkeypatch.setattr(sft, "load_local", lambda *_: pytest.fail("weights loaded without rights"))
    with pytest.raises(SystemExit, match="1"):
        main(args)
    assert "EVIDENCE_REQUIRED" in capsys.readouterr().err
    assert not output.exists()


def test_train_cli_exercises_real_optimizer_on_a_tiny_random_cpu_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    if torch.version.cuda is not None:
        pytest.skip("C09 tiny training requires CPU-only torch")
    torch.set_num_threads(1)
    torch.manual_seed(944)
    arm = sft.SupervisionArm.WORKED
    args, output = _training_args(tmp_path, monkeypatch, arm)
    tokenizer = TinyTokenizer()
    native = PRIMARY_PROFILE.native
    native = replace(native, candidate=replace(native.candidate, pad=0, eos=(1, 0)))
    sft._collate(tokenizer, native, sft._reviewed_rows()[arm])
    tiny = transformers.Qwen3ForCausalLM(
        transformers.Qwen3Config(
            vocab_size=len(tokenizer.vocab) + 2,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=1024,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    ).float()

    def admitted(request: Any, raw: bytes, grant: bytes) -> bytes:
        assert grant == b"{}"
        assert request.source.content_sha256 == supervision._digest(raw)
        return raw

    monkeypatch.setattr(sft, "PRIMARY_PROFILE", type("FixtureProfile", (), {"native": native})())
    monkeypatch.setattr(sft, "authorize_training_bytes", admitted)
    monkeypatch.setattr(sft, "load_local", lambda *_: (tokenizer, tiny))
    assert main([*args, "--stop-at", "1"]) == 0
    metrics = json.loads((output / "metrics.json").read_bytes())
    assert metrics["optimizer_updates"] == 1 and metrics["supervised_tokens"] > 0


def test_reason_root_discovery_and_hosted_shard_coverage(pytestconfig: pytest.Config) -> None:
    assert "tests" in pytestconfig.getini("testpaths")
    modules = sorted(path.name for path in (SHARD_ROOT / "tests").glob("test_*reason*.py"))
    shards = partition()
    assert "test_res944_reason_pipeline.py" in modules
    assert all(sum(module in names for names in shards.values()) == 1 for module in modules)
