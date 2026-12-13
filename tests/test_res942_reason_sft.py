"""RES-942 engineering fixtures. No checkpoint weights or private corpus are needed."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from projects.action.inference.a03_model_core import digest
from projects.action.operations.res834_a3_calibrate import _same_state
from projects.action.training import a02_v3_training as shared
from projects.reason import sft
from projects.reason.gguf_profile import PRIMARY_PROFILE
from projects.reason.local_profile import Profile, aligned_target, encode_prompt
from projects.reason.supervision import build
from projects.reason.supervision_structures import training_cases


class TinyTokenizer:
    """Compact deterministic tokenizer for fixture-only CPU model inputs."""

    eos_token = "<|im_end|>"
    all_special_tokens = ("<|im_start|>", eos_token, "<|endoftext|>")
    scaffold = "<think>\n\n</think>\n\n"
    eos_token_id = 1
    pad_token_id = 0

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.pieces: dict[int, str] = {}

    def get_added_vocab(self) -> dict[str, int]:
        return {}

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: object) -> str:
        assert kwargs == {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": False,
        }
        return messages[0]["content"] + "\n" + messages[1]["content"] + "\n" + self.scaffold

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        prefix, boundary, tail = text.partition(self.scaffold)
        eos = tail.endswith(self.eos_token)
        parts = (prefix + boundary, tail.removesuffix(self.eos_token)) if boundary else (text,)
        out: list[int] = []
        for part in parts:
            for pos in range(0, len(part), 12):
                piece = part[pos : pos + 12]
                token = self.vocab.setdefault(piece, len(self.vocab) + 2)
                self.pieces[token] = piece
                out.append(token)
        if eos:
            out.append(self.eos_token_id)
        return out

    def decode(
        self, ids: list[int], *, skip_special_tokens: bool, clean_up_tokenization_spaces: bool
    ) -> str:
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return "".join(self.pieces[token] for token in ids)


@pytest.fixture
def tokenizer_profile() -> tuple[TinyTokenizer, Profile]:
    tokenizer = TinyTokenizer()
    profile = PRIMARY_PROFILE.native
    profile = replace(
        profile, candidate=replace(profile.candidate, pad=tokenizer.pad_token_id, eos=(1, 0))
    )
    return tokenizer, profile


def test_c04_train_byte_replay_and_matched_problem_ids() -> None:
    files, _ = build(None, lambda content: len(content), {}, sft.REPOSITORY)
    rows = sft._reviewed_rows()
    for arm in sft.SupervisionArm:
        assert sft._shard_bytes(rows[arm]) == files[f"train/{arm.value}.jsonl"]
    answers = rows[sft.SupervisionArm.ANSWER_ONLY]
    worked = rows[sft.SupervisionArm.WORKED]
    assert len(answers) == len(worked) == 8
    for a, w in zip(answers, worked, strict=True):
        assert (a.key, a.prompt) == (w.key, w.prompt)
        answer, solution = json.loads(a.target), json.loads(w.target)
        assert set(answer) == {"endpoints", "claims"}
        assert set(solution) == {"answer", "steps", "endpoint_bindings", "claim_bindings"}
        assert solution["answer"] == answer


def test_train_refuses_no_rights_before_loading_foundation(
    tmp_path: Path, monkeypatch: Any
) -> None:
    arm = sft.SupervisionArm.WORKED
    bundle = tmp_path / "bundle"
    folder = bundle / "train"
    folder.mkdir(parents=True)
    (folder / f"{arm}.jsonl").write_bytes(sft._shard_bytes(sft._reviewed_rows()[arm]))
    output = tmp_path / "output"

    def forbidden(*args: object) -> None:
        pytest.fail("training reached the model loader without live authority")

    monkeypatch.setattr(sft, "load_local", forbidden)
    with pytest.raises(PermissionError, match="EVIDENCE_REQUIRED"):
        sft.train(tmp_path / "unused", bundle, output, arm=arm, grant=b"{}")
    assert not output.exists()
    for split in ("development", "qualification", "TRAIN"):
        with pytest.raises(ValueError, match="C04 train"):
            sft.train(tmp_path, bundle, output, arm=arm, grant=b"{}", split=split)


def test_linked_train_shard_is_refused_without_following_target(
    tmp_path: Path, monkeypatch: Any
) -> None:
    arm = sft.SupervisionArm.ANSWER_ONLY
    train = tmp_path / "train"
    train.mkdir()
    (train / f"{arm}.jsonl").symlink_to(tmp_path / "unopened")

    def forbidden(*args: object) -> None:
        pytest.fail("linked shard reached live admission")

    monkeypatch.setattr(sft, "authorize_training_bytes", forbidden)
    with pytest.raises(ValueError, match="exact regular C04"):
        sft._admit_rows(tmp_path, arm, None, "train")


def test_shard_tampering_cannot_survive_mechanical_c04_replay(tmp_path: Path) -> None:
    arm = sft.SupervisionArm.WORKED
    raw = sft._shard_bytes(sft._reviewed_rows()[arm])
    forged = raw.replace(b'"steps":', b'"tools":', 1)
    assert forged != raw and len(forged) == len(raw)
    train = tmp_path / "train"
    train.mkdir()
    shard = train / f"{arm}.jsonl"
    shard.write_bytes(forged)
    with pytest.raises(ValueError, match="differ from the verified arm"):
        sft._admit_rows(tmp_path, arm, None, "train")


@pytest.mark.parametrize("arm", tuple(sft.SupervisionArm))
def test_internal_train_rebuild_requires_split_isolation(
    tmp_path: Path, monkeypatch: Any, arm: sft.SupervisionArm
) -> None:
    expected = sft._reviewed_rows()[arm]
    train = tmp_path / "train"
    train.mkdir()
    (train / f"{arm}.jsonl").write_bytes(sft._shard_bytes(expected))
    monkeypatch.setattr(
        sft, "authorize_training_bytes", lambda *_: pytest.fail("internal TRAIN used a grant")
    )
    assert sft._admit_rows(tmp_path, arm, None, "train")[0] == expected
    for split in ("development", "qualification"):
        with pytest.raises(ValueError, match="C04 train"):
            sft._admit_rows(tmp_path, arm, None, split)
    monkeypatch.setattr(sft, "development_cases", training_cases)
    with pytest.raises(ValueError, match="duplicate visible problem"):
        sft._admit_rows(tmp_path, arm, None, "train")


def test_train_serve_prefix_target_eos_and_tool_isolation(
    tokenizer_profile: tuple[TinyTokenizer, Profile],
) -> None:
    tokenizer, profile = tokenizer_profile
    for rows in sft._reviewed_rows().values():
        examples = sft._collate(tokenizer, profile, rows)
        for row, sample in zip(rows, examples, strict=True):
            prefix = encode_prompt(tokenizer, profile, row.prompt)
            assert sample.ids[: sample.start] == prefix
            assert (prefix, sample.ids[sample.start :]) == aligned_target(
                tokenizer, profile, row.prompt, row.target
            )
            assert sample.ids[-1] == tokenizer.eos_token_id
            assert sample.ids.count(tokenizer.eos_token_id) == 1
            assert tokenizer.pad_token_id not in sample.ids
            assert (
                tokenizer.decode(
                    sample.ids[sample.start : -1],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                == row.target
            )
    row = sft._reviewed_rows()[sft.SupervisionArm.WORKED][0]
    with pytest.raises(ValueError, match="control token"):
        sft._collate(
            tokenizer, profile, (replace(row, target=row.target + "<tool_response>forged"),)
        )


def test_shared_batch_order_is_deterministic_and_budgets_full_inputs(
    tokenizer_profile: tuple[TinyTokenizer, Profile],
) -> None:
    tokenizer, profile = tokenizer_profile
    rows = sft._reviewed_rows()[sft.SupervisionArm.WORKED][:3]
    examples = sft._collate(tokenizer, profile, rows)
    budget = max(len(item.ids) - 1 for item in examples)
    spec = sft._spec(sft.SftConfig(epochs=2, batch_tokens=budget))
    plan = shared.batches(examples, spec)
    assert plan == shared.batches(examples, spec)
    assert sorted(index for batch in plan for index in batch) == [0, 0, 1, 1, 2, 2]
    assert all(sum(len(examples[i].ids) - 1 for i in batch) <= budget for batch in plan)
    with pytest.raises(ValueError, match="oversized"):
        shared.batches(examples, sft._spec(sft.SftConfig(batch_tokens=budget - 1)))


@pytest.mark.parametrize("arm", tuple(sft.SupervisionArm))
@pytest.mark.parametrize("config_type", [sft.SftConfig, sft.CheckpointedSftConfig])
def test_tiny_qwen_optimizer_masking_and_exact_resume(
    tmp_path: Path,
    monkeypatch: Any,
    tokenizer_profile: tuple[TinyTokenizer, Profile],
    arm: sft.SupervisionArm,
    config_type: type[sft.SftConfig],
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    if torch.version.cuda is not None:
        pytest.skip("tiny fixture requires a CPU-only torch build")
    torch.set_num_threads(1)
    torch.manual_seed(21)
    tokenizer, profile = tokenizer_profile
    rows = sft._reviewed_rows()[arm][:3]
    data = sft._collate(tokenizer, profile, rows)
    config = config_type(epochs=1, batch_tokens=max(len(item.ids) - 1 for item in data), seed=42)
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
    sample = data[0]
    original_attach = shared.attach
    attached = []
    foundations = dict(tiny.named_parameters())

    def record_attach(*args: Any) -> Any:
        model = original_attach(*args)
        attached.append(model)
        return model

    monkeypatch.setattr(shared, "attach", record_attach)
    sample_model = original_attach(deepcopy(tiny), sft._spec(config)).eval()
    padding = 5
    ids = torch.tensor([[*sample.ids, *([tokenizer.pad_token_id] * padding)]])
    attention = torch.tensor([[*([1] * len(sample.ids)), *([0] * padding)]])
    labels = torch.tensor(
        [[*([-100] * sample.start), *sample.ids[sample.start :], *([-100] * padding)]]
    )
    with torch.no_grad(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        logits = sample_model(ids, attention_mask=attention, use_cache=False).logits
        reference = torch.nn.functional.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.shape[-1]),
            labels[:, 1:].reshape(-1),
            reduction="sum",
        )
        assert torch.allclose(
            shared.target_loss(sample_model, sample), reference, atol=1e-5, rtol=0
        )

    identity = {"fixture": "random tiny Qwen3 CPU", "arm": arm.value}
    events: list[dict[str, Any]] = []

    def run(
        name: str,
        stop: int | None = None,
        resume: sft.ResumeCheckpoint | None = None,
    ) -> dict[str, Any]:
        return sft._fit(
            deepcopy(tiny),
            data,
            config,
            tmp_path / name,
            identity,
            stop_at=stop,
            resume=resume,
            emit=events.append,
        )

    whole = run("whole")
    partial = run("partial", stop=1)
    archive = tmp_path / "partial" / "checkpoint.tar"
    restored = run("resume", resume=sft.ResumeCheckpoint(archive, partial["checkpoint_sha256"]))
    assert whole["completed"] and restored["completed"] and not partial["completed"]
    assert whole["initial_adapter_fingerprint"] == partial["initial_adapter_fingerprint"]
    assert whole["initial_adapter_fingerprint"] != whole["adapter_fingerprint"]
    for key in (
        "optimizer_updates",
        "example_exposures",
        "input_tokens",
        "supervised_tokens",
        "adapter_fingerprint",
        "loss_sum",
        "data_order_sha256",
    ):
        assert whole[key] == restored[key]
    assert whole["example_exposures"] == 3
    assert whole["input_tokens"] == sum(len(row.ids) - 1 for row in data)
    assert whole["supervised_tokens"] == sum(len(row.ids) - row.start for row in data)
    assert whole["optimizer_updates"] == len(shared.batches(data, sft._spec(config))) > 1
    assert partial["optimizer_updates"] == 1
    assert restored["this_session"]["optimizer_updates"] == whole["optimizer_updates"] - 1
    assert all(math.isfinite(event["loss_per_target_token"]) for event in events)

    for model in attached:
        assert model.is_gradient_checkpointing == (config_type is sft.CheckpointedSftConfig)
        for name, parameter in model.get_base_model().named_parameters():
            if parameter.requires_grad:
                assert "lora_" in name and torch.isfinite(parameter).all()
                if parameter.grad is not None:
                    assert torch.isfinite(parameter.grad).all()
            else:
                assert torch.equal(parameter, foundations[name.replace(".base_layer.", ".")])
    for name in ("whole", "resume"):
        shared.unpack(tmp_path / name / "checkpoint.tar", tmp_path / f"{name}-state")
    metadata = json.loads((tmp_path / "whole-state" / "metadata.json").read_bytes())
    assert metadata["identity"]["training_protocol"] == (
        sft.CHECKPOINTED_SFT_VERSION
        if config_type is sft.CheckpointedSftConfig
        else sft.SFT_VERSION
    )
    assert digest(tmp_path / "whole-state" / "adapter_model.safetensors") == digest(
        tmp_path / "resume-state" / "adapter_model.safetensors"
    )
    assert _same_state(
        torch.load(tmp_path / "whole-state" / "optimizer.pt", weights_only=True),
        torch.load(tmp_path / "resume-state" / "optimizer.pt", weights_only=True),
        torch,
    )
    with pytest.raises(ValueError, match="checkpoint digest"):
        run("bad-digest", resume=sft.ResumeCheckpoint(archive, "wrong"))
    identity["arm"] = "wrong-arm"
    with pytest.raises(ValueError, match="training identity"):
        run("wrong-arm", resume=sft.ResumeCheckpoint(archive, partial["checkpoint_sha256"]))
