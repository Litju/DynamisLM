"""RES-947 singleton schedule and exact pilot TRAIN admission.

Synthetic engineering fixtures only: a tiny random Qwen3 on CPU and the deterministic
fixture tokenizer from RES-942. No real weights, tokenizer, GPU or qualification material.
The fixture tokenizer cuts text into 12-character pieces, so every one of the real 128 pilot
rows per arm is encoded whole (no truncation) well inside the C05 prompt and generation
budgets, and the tiny model's vocabulary is sized after encoding all five arms.
"""

from __future__ import annotations

import json
import math
import random
import stat
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from projects.action.contracts import a02_v3_contract as v3
from projects.action.inference.a03_model_core import digest
from projects.action.operations.res834_a3_calibrate import _same_state
from projects.action.training import a02_v3_training as shared
from projects.reason import pilot_curriculum, pilot_experiment, sft
from projects.reason.__main__ import main
from projects.reason.gguf_profile import PRIMARY_PROFILE
from projects.reason.inference_protocol import InferenceArm, build_prompt
from projects.reason.pilot_experiment import ARMS, PilotArm, matched_order, training_rows
from projects.reason.supervision import _digest
from projects.reason.supervision_structures import development_cases as c04_development_cases

from dynamislm.serialization import canonical_hash
from test_res942_reason_sft import TinyTokenizer

TRAINED = tuple(arm for arm, spec in ARMS.items() if spec.trained)
# Pinned on unmodified main f6025a1 before the singleton schedule existed.
HISTORICAL_BATCHES = "sha256:802af1412e0fd5fb87e785c3a9e4f65ba6df4d31b8788cd9708036c8c21e0772"
ACTION_SPECIFICATION = "35713a1fbe91c73d78493c8a824659a9d82378d0b13cb85b53a37b09b8351d4d"
REASON_SPECIFICATIONS = {
    "SftConfig": (
        "06af2b0d7af73be78910a48cba096ca2620ca555d340223797131b7b7ca66058",
        "sha256:2ba0d57993c25605df868fea1306aa48e7be8a661e17cef6ea58c9986722fd29",
    ),
    "CheckpointedSftConfig": (
        "1f0663cac2fa51e4accc2714e359555b99845f999d2811f3f23fff7c30130084",
        "sha256:12dd8fc444fcf3bd095f14887f916026b7ac58aba3b938dedb47b76a5dc5101e",
    ),
}


def _historical_cases() -> list[list[list[int]]]:
    out = []
    rng = random.Random(20261217)
    for n, budget, epochs, seed in (
        (1, 50, 1, 0),
        (7, 40, 2, 541),
        (33, 120, 3, 942),
        (128, 4096, 1, 943),
        (64, 200, 2, 7),
    ):
        data = []
        for i in range(n):
            length = rng.randint(3, 38)
            data.append(
                shared.TokenExample(list(range(length)), rng.randint(1, length - 1), f"e{i}")
            )
        spec = {
            "adaptation": {"optimizer": {"epochs": epochs, "batch_tokens": budget, "seed": seed}}
        }
        out.append(shared.batches(data, spec))
    return out


def test_historical_batches_and_specification_hashes_are_unchanged() -> None:
    plans = _historical_cases()
    assert canonical_hash(plans) == HISTORICAL_BATCHES
    assert any(len(batch) > 1 for plan in plans for batch in plan)
    action = shared.specification()
    assert "schedule" not in action["adaptation"]["optimizer"]
    assert v3.sha256(v3.canonical(action).encode()) == ACTION_SPECIFICATION
    for config in (sft.DEFAULT_CONFIG, sft.CheckpointedSftConfig()):
        spec = sft._spec(config)
        assert "schedule" not in spec["adaptation"]["optimizer"]
        assert (
            v3.sha256(v3.canonical(spec).encode()),
            canonical_hash(config),
        ) == REASON_SPECIFICATIONS[type(config).__name__]


def _examples(lengths: list[int]) -> list[shared.TokenExample]:
    return [shared.TokenExample(list(range(n)), 1, f"e{i}") for i, n in enumerate(lengths)]


def test_singleton_schedule_is_one_example_per_update_in_seeded_order() -> None:
    data = _examples([5, 3, 9, 4, 7, 2, 6])
    optimizer = {"epochs": 3, "batch_tokens": 64, "seed": 943}
    greedy = shared.batches(data, {"adaptation": {"optimizer": optimizer}})
    single = shared.batches(
        data, {"adaptation": {"optimizer": {**optimizer, "schedule": "singleton"}}}
    )
    assert any(len(batch) > 1 for batch in greedy)
    assert single == [
        [index] for epoch in range(3) for index in matched_order(len(data), 943, epoch)
    ]
    assert [i for batch in greedy for i in batch] == [i for batch in single for i in batch]
    # batch_tokens still bounds each single example; boundaries are still validated.
    bounded = {**optimizer, "schedule": "singleton", "batch_tokens": 7}
    with pytest.raises(ValueError, match="oversized"):
        shared.batches(data, {"adaptation": {"optimizer": bounded}})
    bad = [*data[:2], shared.TokenExample([1, 2, 3], 3, "boundary")]
    with pytest.raises(ValueError, match="invalid training boundaries"):
        shared.batches(bad, {"adaptation": {"optimizer": {**optimizer, "schedule": "singleton"}}})
    for value in ("Singleton", "greedy", "", None, 1, ["singleton"]):
        spec = {"adaptation": {"optimizer": {**optimizer, "schedule": value}}}
        with pytest.raises(ValueError, match="unknown optimizer schedule"):
            shared.batches(data, spec)


def test_pilot_config_is_fixed_to_the_frozen_plan() -> None:
    config = sft.PilotSftConfig()
    assert isinstance(config, sft.CheckpointedSftConfig)
    assert (config.seed, config.learning_rate, config.epochs) == (
        pilot_experiment.TRAINING_SEED,
        pilot_experiment.LEARNING_RATE,
        pilot_experiment.EPOCHS,
    )
    assert config.seed == pilot_experiment.ORDER_SEED
    spec = sft._spec(config)
    assert spec["adaptation"]["optimizer"]["schedule"] == "singleton"
    assert spec["gradient_checkpointing"]
    assert spec["adaptation"]["optimizer"]["batch_tokens"] == PRIMARY_PROFILE.native.context_limit
    assert canonical_hash(config) != canonical_hash(sft.CheckpointedSftConfig(seed=943))
    for change in ({"seed": 942}, {"learning_rate": 0.0001}, {"epochs": 2}, {"batch_tokens": 8}):
        with pytest.raises(ValueError, match="fixed by the frozen plan"):
            sft.PilotSftConfig(**change)
    with pytest.raises(ValueError, match="only through train_pilot"):
        sft.train(Path("unused"), Path("unused"), Path("unused"), arm=sft.SupervisionArm.WORKED,
                  config=config)  # fmt: skip


def test_pilot_shards_are_written_privately_with_their_manifest(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    manifest = sft.write_pilot_shards(bundle)
    assert stat.S_IMODE(bundle.stat().st_mode) == 0o700
    folder = bundle / "pilot-train"
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert sorted(path.name for path in folder.iterdir()) == sorted(
        [f"{arm.value}.jsonl" for arm in TRAINED] + ["manifest.json"]
    )
    assert json.loads((folder / "manifest.json").read_bytes()) == manifest
    assert manifest["frozen_plan_sha256"] == sft.PILOT_PLAN_SHA256
    assert manifest["curriculum"] == pilot_curriculum.PILOT_VERSION
    for arm in TRAINED:
        path = folder / f"{arm.value}.jsonl"
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        raw = path.read_bytes()
        assert raw == pilot_experiment.shard_bytes(training_rows(arm))
        assert manifest["shards"][arm.value]["sha256"] == _digest(raw)
        assert manifest["shards"][arm.value]["rows"] == 128
    assert {arm.value: manifest["shards"][arm.value]["sha256"] for arm in TRAINED} == {
        arm: f"sha256:{digest}" for arm, digest in sft._CUDA_TRAIN_DIGESTS.items()
    }
    with pytest.raises(FileExistsError):
        sft.write_pilot_shards(bundle)
    with pytest.raises(ValueError, match="outside Git"):
        sft.write_pilot_shards(sft.REPOSITORY / "pilot-bundle")
    assert not (sft.REPOSITORY / "pilot-bundle").exists()


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("pilot") / "bundle"
    sft.write_pilot_shards(path)
    return path


def _copy(bundle: Path, tmp_path: Path) -> Path:
    out = tmp_path / "bundle"
    (out / "pilot-train").mkdir(parents=True)
    for path in (bundle / "pilot-train").iterdir():
        (out / "pilot-train" / path.name).write_bytes(path.read_bytes())
    return out


@pytest.fixture
def no_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sft, "load_local", lambda *_: pytest.fail("weights loaded"))


@pytest.mark.usefixtures("no_weights")
def test_pilot_admission_rejects_tampering_development_and_links(
    tmp_path: Path, bundle: Path
) -> None:
    arm = PilotArm.D
    out = tmp_path / "out"
    assert sft._admit_pilot_rows(bundle, arm)[1] == _digest(
        (bundle / "pilot-train" / f"{arm}.jsonl").read_bytes()
    )
    copy = _copy(bundle, tmp_path)
    shard = copy / "pilot-train" / f"{arm}.jsonl"
    raw = shard.read_bytes()

    def rejected(data: bytes, match: str) -> None:
        shard.write_bytes(data)
        with pytest.raises(ValueError, match=match):
            sft.train_pilot(tmp_path, copy, out, arm=arm)
        assert not out.exists()

    forged = raw.replace(b'"steps', b'"stepz', 1)
    assert forged != raw and len(forged) == len(raw)
    rejected(forged, "differ from the verified arm")
    rejected(raw + b"\n", "exact regular pilot")
    rejected(raw[:-1], "exact regular pilot")
    # A development row substituted for the last training row.
    case = pilot_experiment.development_cases()[0]
    solution = case.worked_solutions[0]
    prompt = build_prompt(case.task, InferenceArm.DIRECT)
    encode = ARMS[arm].encode
    assert encode is not None
    dev = pilot_experiment.PilotRow(
        _digest(prompt.encode()), case.task.id, prompt, encode(solution)
    )
    lines = raw.splitlines(keepends=True)
    rejected(b"".join(lines[:-1]) + pilot_experiment.shard_bytes([dev]), "pilot train")
    rejected(raw.replace(b"\n", b"\r\n", 1), "exact regular pilot")
    shard.write_bytes(raw)
    shard.unlink()
    shard.symlink_to(bundle / "pilot-train" / f"{arm}.jsonl")
    with pytest.raises(ValueError, match="exact regular pilot"):
        sft.train_pilot(tmp_path, copy, out, arm=arm)
    shard.unlink()
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / "pilot-train").symlink_to(bundle / "pilot-train")
    with pytest.raises(ValueError, match="exact regular pilot"):
        sft.train_pilot(tmp_path, linked, out, arm=arm)
    shard.mkdir()
    with pytest.raises(ValueError, match="exact regular pilot"):
        sft.train_pilot(tmp_path, copy, out, arm=arm)
    with pytest.raises(ValueError, match="outside Git"):
        sft.train_pilot(tmp_path, sft.REPOSITORY, out, arm=arm)
    with pytest.raises(ValueError, match="outside Git"):
        sft.train_pilot(tmp_path, bundle, sft.REPOSITORY / "pilot-out", arm=arm)
    assert not out.exists() and not (sft.REPOSITORY / "pilot-out").exists()


@pytest.mark.usefixtures("no_weights")
def test_pilot_admission_rejects_untrained_and_foreign_arms(tmp_path: Path, bundle: Path) -> None:
    for arm in (PilotArm.A, sft.SupervisionArm.WORKED, "D-steps-first-worked", None):
        with pytest.raises(ValueError, match="trained registered pilot arm"):
            sft.train_pilot(tmp_path, bundle, tmp_path / "out", arm=arm)  # type: ignore[arg-type]
    assert not (tmp_path / "out").exists()


def test_cuda_admits_only_frozen_internal_train_before_loading(
    tmp_path: Path, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arm = PilotArm.B
    output = tmp_path / "out"
    config = sft.CudaPilotSftConfig()

    class LoadBoundaryError(Exception):
        pass

    def load(snapshot: Path, profile: Any, *, device: str) -> None:
        assert device == "cuda"
        raise LoadBoundaryError

    monkeypatch.setattr(sft, "load_local", load)
    with pytest.raises(LoadBoundaryError):
        sft.train_pilot(tmp_path, bundle, output, arm=arm, config=config)
    with pytest.raises(PermissionError):
        sft.train_pilot(tmp_path, bundle, output, arm=arm, config=config, grant=b"{}")

    copied = _copy(bundle, tmp_path)
    shard = copied / "pilot-train" / f"{arm.value}.jsonl"
    other = (bundle / "pilot-train" / f"{PilotArm.F.value}.jsonl").read_bytes()
    shard.write_bytes(other)
    with pytest.raises(ValueError, match="pilot train"):
        sft.train_pilot(tmp_path, copied, output, arm=arm, config=config)

    monkeypatch.setitem(sft._CUDA_TRAIN_DIGESTS, arm.value, "0" * 64)
    with pytest.raises(ValueError, match="authorized CUDA shard"):
        sft.train_pilot(tmp_path, bundle, output, arm=arm, config=config)
    assert not output.exists()


@pytest.mark.usefixtures("no_weights")
def test_development_and_qualification_identities_are_rejected_independently(
    tmp_path: Path, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arm = PilotArm.B
    real = pilot_experiment.training_cases()
    development = pilot_experiment.development_cases()
    c04_development = c04_development_cases()
    # Byte replay alone cannot catch generator drift that admits a held-out case: the
    # independent identity audit must, even when the drifted shard bytes "match".
    monkeypatch.setattr(pilot_experiment, "training_cases", lambda: (*real, development[0]))
    copy = _copy(bundle, tmp_path)
    leaked = pilot_experiment.shard_bytes(training_rows(arm))
    (copy / "pilot-train" / f"{arm}.jsonl").write_bytes(leaked)
    with pytest.raises(ValueError, match="development material"):
        sft.train_pilot(tmp_path, copy, tmp_path / "out", arm=arm)
    # C04 development cases are not pilot cases and fail pilot verification outright.
    monkeypatch.setattr(pilot_experiment, "training_cases", lambda: (*real, c04_development[0]))
    with pytest.raises(ValueError, match="not a pilot curriculum case"):
        training_rows(arm)
    monkeypatch.setattr(pilot_experiment, "training_cases", lambda: real[:-1])
    rows = training_rows(arm)
    with pytest.raises(ValueError, match="exactly the pilot TRAIN inventory"):
        sft._audit_pilot_rows(rows)
    with pytest.raises(ValueError, match="exactly the pilot TRAIN inventory"):
        sft._audit_pilot_rows((*rows, rows[0]))
    monkeypatch.undo()
    rows = training_rows(arm)
    sft._audit_pilot_rows(rows)
    prompt = build_prompt(c04_development[0].task, InferenceArm.DIRECT)
    c04_key = _digest(prompt.encode())
    with pytest.raises(ValueError, match="development material"):
        sft._audit_pilot_rows((*rows[:-1], replace(rows[-1], key=c04_key)))
    with pytest.raises(ValueError, match="development material"):
        sft._audit_pilot_rows((*rows[:-1], replace(rows[-1], case_id=c04_development[0].task.id)))
    family = real[0].scenario.family
    monkeypatch.setattr(pilot_curriculum, "RESERVED_NAMES", frozenset({family}))
    with pytest.raises(ValueError, match="qualification or non-pilot"):
        sft._audit_pilot_rows(rows)
    monkeypatch.undo()
    with pytest.raises(ValueError, match="qualification or non-pilot"):
        sft._audit_pilot_rows((*rows[:-1], replace(rows[-1], key=rows[0].key + "x")))
    monkeypatch.setattr(pilot_curriculum, "PILOT_VERSION", "reason-c12-pilot/0.0.0")
    with pytest.raises(ValueError, match="qualification or non-pilot"):
        sft._audit_pilot_rows(rows)


@pytest.mark.usefixtures("no_weights")
def test_pilot_path_rejects_any_non_singleton_schedule(
    tmp_path: Path, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = sft._spec

    def patched(value: object) -> Any:
        def spec(config: sft.SftConfig) -> dict[str, Any]:
            out = original(config)
            if value is None:
                del out["adaptation"]["optimizer"]["schedule"]
            else:
                out["adaptation"]["optimizer"]["schedule"] = value
            return out

        return spec

    for value in (None, "greedy"):
        monkeypatch.setattr(sft, "_spec", patched(value))
        with pytest.raises(ValueError, match="frozen singleton configuration"):
            sft.train_pilot(tmp_path, bundle, tmp_path / "out", arm=PilotArm.B)
    monkeypatch.undo()
    for deadline in (float("nan"), 5, None):
        with pytest.raises(ValueError, match="deadline"):
            sft.train_pilot(
                tmp_path,
                bundle,
                tmp_path / "out",
                arm=PilotArm.B,
                deadline=deadline,  # type: ignore[arg-type]
            )
    assert not (tmp_path / "out").exists()


def test_pilot_cli_refuses_untrained_arm_and_bad_deadline(
    tmp_path: Path, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sft, "load_local", lambda *_: pytest.fail("weights loaded"))
    base = ["train-pilot", "--native", str(tmp_path), "--bundle", str(bundle)]
    with pytest.raises(SystemExit):
        main([*base, "--output", str(tmp_path / "o"), "--arm", PilotArm.A.value])
    with pytest.raises(SystemExit, match="1"):
        main([*base, "--output", str(tmp_path / "o"), "--arm", "B-steps-first-answer-only",
              "--deadline-seconds", "nan"])  # fmt: skip
    with pytest.raises(SystemExit, match="1"):
        main([*base, "--output", str(tmp_path / "o"), "--arm", "B-steps-first-answer-only",
              "--resume", str(tmp_path / "x")])  # fmt: skip
    assert not (tmp_path / "o").exists()
    assert main(["prepare-pilot-shards", "--output", str(tmp_path / "cli-bundle")]) == 0
    for arm in TRAINED:
        assert (tmp_path / "cli-bundle" / "pilot-train" / f"{arm}.jsonl").read_bytes() == (
            bundle / "pilot-train" / f"{arm}.jsonl"
        ).read_bytes()


# --- Tiny random CPU training over the real 128 pilot rows per arm ----------------------------


@pytest.fixture(scope="module")
def tiny() -> tuple[TinyTokenizer, Any, Any]:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    if torch.version.cuda is not None:
        pytest.skip("tiny fixture requires a CPU-only torch build")
    tokenizer = TinyTokenizer()
    native = PRIMARY_PROFILE.native
    native = replace(native, candidate=replace(native.candidate, pad=0, eos=(1, 0)))
    for arm in TRAINED:
        rows = training_rows(arm)
        sft._collate(tokenizer, native, [sft._Row(r.key, r.prompt, r.target) for r in rows])
    torch.manual_seed(947)
    model = transformers.Qwen3ForCausalLM(
        transformers.Qwen3Config(
            vocab_size=len(tokenizer.vocab) + 2,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=4096,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    ).float()
    return tokenizer, native, model


def _unpacked(output: Path, destination: Path) -> dict[str, Any]:
    shared.unpack(output / "checkpoint.tar", destination)
    value: dict[str, Any] = json.loads((destination / "metadata.json").read_bytes())
    return value


@pytest.mark.parametrize("arm", TRAINED)
def test_tiny_pilot_arm_counts_order_masking_frozen_base_and_resume(
    tmp_path: Path,
    bundle: Path,
    monkeypatch: pytest.MonkeyPatch,
    tiny: tuple[TinyTokenizer, Any, Any],
    arm: PilotArm,
) -> None:
    torch = pytest.importorskip("torch")

    torch.set_num_threads(1)
    tokenizer, native, base = tiny
    foundations = {name: value.detach().clone() for name, value in base.named_parameters()}
    loaded: list[Any] = []
    attached: list[Any] = []
    original_attach = shared.attach

    def load(*_: object) -> tuple[TinyTokenizer, Any]:
        loaded.append(deepcopy(base))
        return tokenizer, loaded[-1]

    def record_attach(*args: Any) -> Any:
        attached.append(original_attach(*args))
        return attached[-1]

    monkeypatch.setattr(sft, "PRIMARY_PROFILE", type("Fixture", (), {"native": native})())
    monkeypatch.setattr(sft, "load_local", load)
    monkeypatch.setattr(shared, "attach", record_attach)
    events: list[dict[str, Any]] = []

    def run(name: str, **kwargs: Any) -> dict[str, Any]:
        return sft.train_pilot(tmp_path, bundle, tmp_path / name, arm=arm, emit=events.append,
                               **kwargs)  # fmt: skip

    whole = run("whole")
    rows = training_rows(arm)
    order = matched_order(128, 943)
    assert len(rows) == 128 and sorted(order) == list(range(128)) and order != list(range(128))
    assert [row.key for row in rows] == [row.key for row in training_rows(PilotArm.B)]
    data = sft._collate(tokenizer, native, [sft._Row(r.key, r.prompt, r.target) for r in rows])
    assert whole["completed"] and whole["next_step"] == whole["total_steps"] == 128
    assert whole["example_exposures"] == whole["optimizer_updates"] == 128
    assert whole["steps_this_session"] == 128
    assert whole["input_tokens"] == sum(len(row.ids) - 1 for row in data)
    assert (
        whole["supervised_tokens"]
        == whole["target_tokens"]
        == sum(len(row.ids) - row.start for row in data)
    )
    assert [event["step"] for event in events] == list(range(1, 129))
    assert all(event["example_exposures"] == event["optimizer_updates"] == 1 for event in events)
    assert [event["supervised_tokens"] for event in events] == [
        len(data[i].ids) - data[i].start for i in order
    ]
    assert all(math.isfinite(event["loss_per_target_token"]) for event in events)
    assert whole["data_order_sha256"] == v3.sha256(
        v3.canonical([[rows[i].key] for i in order]).encode()
    )
    assert whole["checkpoint_sha256"] == digest(tmp_path / "whole" / "checkpoint.tar")
    assert json.loads((tmp_path / "whole" / "metrics.json").read_bytes()) == whole
    metadata = _unpacked(tmp_path / "whole", tmp_path / "whole-state")
    identity = metadata["identity"]
    assert identity == whole["identity"]
    assert (
        identity
        | {
            "frozen_plan_sha256": sft.PILOT_PLAN_SHA256,
            "corpus_version": pilot_curriculum.PILOT_VERSION,
            "experiment_version": pilot_experiment.EXPERIMENT_VERSION,
            "corpus_arm": arm.value,
            "representation": ARMS[arm].representation,
            "target": ARMS[arm].target.value,
            "corpus_sha256": _digest((bundle / "pilot-train" / f"{arm}.jsonl").read_bytes()),
            "schedule": "singleton",
            "example_order": canonical_hash([rows[i].key for i in order]),
            "training_protocol": sft.PILOT_SFT_VERSION,
            "training_config": canonical_hash(sft.PilotSftConfig()),
            "admission": "exact-internal-c12-pilot-train",
            "native_initialization": canonical_hash(native.candidate),
            "token_profile": native.identity,
        }
        == identity
    )
    assert metadata["specification_sha256"] == v3.sha256(
        v3.canonical(sft._spec(sft.PilotSftConfig())).encode()
    )
    assert whole["initial_adapter_fingerprint"] != whole["adapter_fingerprint"]

    # Target-only masking: the trainer's loss equals a reference that labels only targets.
    sample = data[order[0]]
    model = attached[0]
    model.eval()
    ids = torch.tensor([[*sample.ids, 0, 0]])
    labels = torch.tensor([[*([-100] * sample.start), *sample.ids[sample.start :], -100, -100]])
    with torch.no_grad(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        logits = model(
            ids, attention_mask=torch.tensor([[1] * len(sample.ids) + [0, 0]]), use_cache=False
        ).logits
        reference = torch.nn.functional.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.shape[-1]),
            labels[:, 1:].reshape(-1),
            reduction="sum",
        )
        assert torch.allclose(shared.target_loss(model, sample), reference, atol=1e-5, rtol=1e-6)
    # Frozen foundation weights: only LoRA tensors are trainable and the base is bitwise intact.
    for wrapped in attached:
        for name, parameter in wrapped.get_base_model().named_parameters():
            if parameter.requires_grad:
                assert "lora_" in name
            else:
                assert torch.equal(parameter, foundations[name.replace(".base_layer.", ".")])
    for name, value in base.named_parameters():
        assert torch.equal(value, foundations[name])

    if arm not in (PilotArm.B, PilotArm.D):
        return
    # Exact resume: interrupt (stop cursor for B, an expired deadline for D), then finish.
    events.clear()
    if arm is PilotArm.B:
        partial = run("partial", stop_at=5)
        assert partial["next_step"] == partial["optimizer_updates"] == 5
    else:
        partial = run("partial", deadline=time.monotonic())
        assert partial["next_step"] == partial["optimizer_updates"] == 0
    assert not partial["completed"]
    archive = tmp_path / "partial" / "checkpoint.tar"
    receipt = sft.ResumeCheckpoint(archive, partial["checkpoint_sha256"])
    restored = run("resume", resume=receipt)
    assert restored["completed"]
    assert restored["this_session"]["optimizer_updates"] == 128 - partial["next_step"]
    for key in (
        "optimizer_updates",
        "example_exposures",
        "input_tokens",
        "supervised_tokens",
        "adapter_fingerprint",
        "initial_adapter_fingerprint",
        "loss_sum",
        "data_order_sha256",
        "specification_sha256",
        "identity",
        "total_steps",
    ):
        assert whole[key] == restored[key], key
    _unpacked(tmp_path / "resume", tmp_path / "resume-state")
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        assert digest(tmp_path / "whole-state" / name) == digest(tmp_path / "resume-state" / name)
    assert _same_state(
        torch.load(tmp_path / "whole-state" / "optimizer.pt", weights_only=True),
        torch.load(tmp_path / "resume-state" / "optimizer.pt", weights_only=True),
        torch,
    )
    # Identity mismatches are refused before any training step.
    other = PilotArm.D if arm is PilotArm.B else PilotArm.B
    with pytest.raises(ValueError, match="training identity differs"):
        sft.train_pilot(tmp_path, bundle, tmp_path / "wrong-arm", arm=other, resume=receipt)
    with pytest.raises(ValueError, match="checkpoint digest"):
        run("wrong-digest", resume=sft.ResumeCheckpoint(archive, "sha256:" + "0" * 64))
    identity = {k: v for k, v in partial["identity"].items() if k in _CALLER_IDENTITY}
    for config in (sft.CheckpointedSftConfig(seed=943), sft.SftConfig(seed=943)):
        with pytest.raises(ValueError, match="training identity differs"):
            sft._fit(
                deepcopy(base),
                data,
                config,
                tmp_path / f"wrong-schedule-{type(config).__name__}",
                identity,
                stop_at=None,
                resume=receipt,
                emit=events.append,
            )
    swapped = dict(identity, schedule="greedy")
    with pytest.raises(ValueError, match="training identity differs"):
        sft._fit(deepcopy(base), data, sft.PilotSftConfig(), tmp_path / "wrong-id", swapped,
                 stop_at=None, resume=receipt, emit=events.append)  # fmt: skip
    for name in ("wrong-arm", "wrong-digest", "wrong-id", "wrong-schedule-SftConfig"):
        assert not (tmp_path / name / "checkpoint.tar").exists()


_CALLER_IDENTITY = frozenset(
    {
        "native_initialization",
        "token_profile",
        "corpus_version",
        "experiment_version",
        "frozen_plan_sha256",
        "corpus_arm",
        "representation",
        "target",
        "corpus_sha256",
        "schedule",
        "example_order",
        "admission",
    }
)
