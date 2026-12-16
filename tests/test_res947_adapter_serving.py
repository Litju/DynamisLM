from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from projects.action.inference.a03_model_core import digest
from projects.reason import adapter_serving as serving
from projects.reason.adapter_serving import (
    F32_SERVING_THRESHOLDS,
    Q8_0_SERVING_THRESHOLDS,
    REASON_DEADLINE_GATE,
    REASON_LORA,
    AdapterServingProfile,
    ConvertedAdapter,
    DeadlineGate,
    EquivalenceThresholds,
    TokenScores,
    compare_scores,
    greedy_agreement,
    lora_request,
    parse_forced_scores,
    primary_adapter_profile,
    token_grammar,
    validate_adapter,
    verify_lora_gguf,
)
from projects.reason.gguf_profile import LLAMA_REVISION, PRIMARY_PROFILE
from projects.reason.local_profile import QWEN17, Profile

from dynamislm.serialization import canonical_hash

GEOMETRY = {
    "num_hidden_layers": 2,
    "hidden_size": 64,
    "head_dim": 16,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
}
D1, D2, D3 = "1" * 64, "2" * 64, "3" * 64


def _config(**changes: Any) -> dict[str, Any]:
    """The exact adapter_config.json PEFT 0.16.0 writes for the Reason SFT LoRA."""
    return {
        "alpha_pattern": {},
        "auto_mapping": None,
        "base_model_name_or_path": "/owner/snapshot/qwen17",
        "bias": "none",
        "corda_config": None,
        "eva_config": None,
        "exclude_modules": None,
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "layer_replication": None,
        "layers_pattern": None,
        "layers_to_transform": None,
        "loftq_config": {},
        "lora_alpha": 8,
        "lora_bias": False,
        "lora_dropout": 0.05,
        "megatron_config": None,
        "megatron_core": "megatron.core",
        "modules_to_save": None,
        "peft_type": "LORA",
        "qalora_group_size": 16,
        "r": 4,
        "rank_pattern": {},
        "revision": None,
        "target_modules": ["v_proj", "q_proj"],
        "task_type": "CAUSAL_LM",
        "trainable_token_indices": None,
        "use_dora": False,
        "use_qalora": False,
        "use_rslora": False,
        **changes,
    }


def _tensors() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for layer in range(2):
        for module, width in (("q_proj", 64), ("v_proj", 32)):
            prefix = f"base_model.model.model.layers.{layer}.self_attn.{module}"
            out[f"{prefix}.lora_A.weight"] = {"dtype": "F32", "shape": [4, 64]}
            out[f"{prefix}.lora_B.weight"] = {"dtype": "F32", "shape": [width, 4]}
    return out


def _gguf(
    path: Path, metadata: dict[str, Any], tensors: dict[str, tuple[int, tuple[int, ...]]]
) -> None:
    """Write a synthetic GGUF v3 header (no tensor data is needed by the inventory reader)."""

    def text(value: str) -> bytes:
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, value in metadata.items():
        out += text(key)
        if isinstance(value, str):
            out += struct.pack("<I", 8) + text(value)
        elif isinstance(value, float):
            out += struct.pack("<If", 6, value)
        else:
            out += struct.pack("<II", 4, value)
    for name, (kind, shape) in tensors.items():
        out += text(name) + struct.pack("<I", len(shape))
        out += b"".join(struct.pack("<Q", dim) for dim in shape)
        out += struct.pack("<IQ", kind, 0)
    path.write_bytes(out)


def _lora_inventory() -> dict[str, tuple[int, tuple[int, ...]]]:
    out: dict[str, tuple[int, tuple[int, ...]]] = {}
    for layer in range(2):
        out[f"blk.{layer}.attn_q.weight.lora_a"] = (0, (64, 4))
        out[f"blk.{layer}.attn_q.weight.lora_b"] = (0, (4, 64))
        out[f"blk.{layer}.attn_v.weight.lora_a"] = (0, (64, 4))
        out[f"blk.{layer}.attn_v.weight.lora_b"] = (0, (4, 32))
    return out


LORA_METADATA = {
    "general.architecture": "qwen3",
    "general.type": "adapter",
    "adapter.type": "lora",
    "adapter.lora.alpha": 8.0,
}


def test_lora_contract_is_derived_from_the_reason_sft_specification() -> None:
    assert REASON_LORA == serving.LoraContract(4, 8, 0.05, ("q_proj", "v_proj"))
    assert serving.LORA_OUTTYPE == "f32"


def test_adapter_contract_fails_closed_on_every_deviation() -> None:
    validate_adapter(_config(), _tensors(), GEOMETRY)
    changes: tuple[dict[str, Any], ...] = (
        {"r": 8},
        {"r": 4.0},
        {"lora_alpha": 16},
        {"lora_dropout": 0.1},
        {"target_modules": ["q_proj", "k_proj", "v_proj"]},
        {"target_modules": ["q_proj", "q_proj", "v_proj"]},
        {"target_modules": "q_proj|v_proj"},
        {"bias": "lora_only"},
        {"modules_to_save": ["lm_head"]},
        {"use_rslora": True},
        {"use_dora": True},
        {"fan_in_fan_out": True},
        {"lora_bias": True},
        {"layers_to_transform": [0]},
        {"rank_pattern": {"q_proj": 8}},
        {"alpha_pattern": {"q_proj": 16}},
        {"alora_invocation_tokens": [1, 2]},
        {"invocation_string": "<|assistant|>"},
        {"peft_type": "IA3"},
        # Review RES-947 phase 5: the former deny-list accepted all of these.
        {"layer_replication": [[0, 1]]},
        {"init_lora_weights": "pissa"},
        {"init_lora_weights": "olora"},
        {"init_lora_weights": "corda"},
        {"init_lora_weights": "eva"},
        {"init_lora_weights": "loftq"},
        {"init_lora_weights": False},
        {"init_lora_weights": 1},
        {"use_qalora": True},
        {"target_parameters": ["mlp.experts.down_proj"]},
        {"target_parameters": None},
        {"megatron_config": {}},
        {"megatron_core": "other.core"},
        {"inference_mode": False},
        {"ensure_weight_tying": True},
        {"a_future_peft_option": None},
        {"exclude_modules": ["q_proj"]},
        {"loftq_config": {"loftq_bits": 4}},
        {"corda_config": {}},
        {"eva_config": {}},
        {"qalora_group_size": 32},
        {"revision": "main"},
        {"auto_mapping": {"base_model_class": "X"}},
        {"trainable_token_indices": [1]},
        {"lora_alpha": 8.0},
        {"lora_alpha": True},
        {"use_rslora": 0},
        {"base_model_name_or_path": ""},
        {"base_model_name_or_path": None},
        {"target_modules": ["q_proj", 7]},
    )
    for change in changes:
        with pytest.raises(ValueError, match="contract"):
            validate_adapter(_config(**change), _tensors(), GEOMETRY)
    for key in _config():
        incomplete = _config()
        del incomplete[key]
        with pytest.raises(ValueError, match="contract"):
            validate_adapter(incomplete, _tensors(), GEOMETRY)
    missing = _tensors()
    missing.pop(next(iter(missing)))
    extra = {**_tensors(), "base_model.model.lm_head.weight": {"dtype": "F32", "shape": [1, 64]}}
    half = _tensors()
    first = next(iter(half))
    half[first] = {**half[first], "dtype": "F16"}
    shape = _tensors()
    shape[first] = {**shape[first], "shape": [8, 64]}
    for tensors in (missing, extra):
        with pytest.raises(ValueError, match="inventory"):
            validate_adapter(_config(), tensors, GEOMETRY)
    for tensors in (half, shape):
        with pytest.raises(ValueError, match="FP32 LoRA"):
            validate_adapter(_config(), tensors, GEOMETRY)
    with pytest.raises(ValueError, match="inventory"):
        validate_adapter(_config(), _tensors(), {**GEOMETRY, "num_hidden_layers": 3})


def test_safetensors_header_reader_is_bounded(tmp_path: Path) -> None:
    header = json.dumps({"__metadata__": {"format": "pt"}, **_tensors()}).encode()
    path = tmp_path / "adapter_model.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header)
    assert serving._safetensors_header(path) == _tensors()
    path.write_bytes(struct.pack("<Q", 1 << 40))
    with pytest.raises(ValueError, match="safetensors"):
        serving._safetensors_header(path)
    path.write_bytes(struct.pack("<Q", 100) + b"{}")
    with pytest.raises(ValueError, match="truncated"):
        serving._safetensors_header(path)
    tensor = next(iter(_tensors()))
    duplicated = (
        "{" + f'"{tensor}": {{"dtype": "F32", "shape": [4, 64]}}, '
        f'"{tensor}": {{"dtype": "F16", "shape": [4, 64]}}' + "}"
    ).encode()
    path.write_bytes(struct.pack("<Q", len(duplicated)) + duplicated)
    with pytest.raises(ValueError, match="duplicate"):
        serving._safetensors_header(path)


def test_converted_gguf_inventory_must_be_the_f32_reason_lora(tmp_path: Path) -> None:
    path = tmp_path / "adapter.gguf"
    _gguf(path, LORA_METADATA, _lora_inventory())
    assert verify_lora_gguf(path, GEOMETRY)["tensors"] == 8
    bad_cases: list[tuple[dict[str, Any], dict[str, tuple[int, tuple[int, ...]]]]] = [
        ({**LORA_METADATA, "adapter.lora.alpha": 16.0}, _lora_inventory()),
        ({**LORA_METADATA, "general.type": "model"}, _lora_inventory()),
        ({**LORA_METADATA, "general.architecture": "llama"}, _lora_inventory()),
        (LORA_METADATA, {**_lora_inventory(), "blk.0.attn_k.weight.lora_a": (0, (64, 4))}),
        (LORA_METADATA, {**_lora_inventory(), "blk.0.attn_q.weight.lora_a": (1, (64, 4))}),
        (LORA_METADATA, {**_lora_inventory(), "blk.0.attn_q.weight.lora_b": (0, (4, 32))}),
    ]
    for metadata, tensors in bad_cases:
        path.unlink()
        _gguf(path, metadata, tensors)
        with pytest.raises(ValueError, match="expected F32 Reason LoRA"):
            verify_lora_gguf(path, GEOMETRY)
    path.write_bytes(b"GGUF" + struct.pack("<I", 2))
    with pytest.raises(ValueError, match="version 3"):
        serving.read_gguf_inventory(path)
    path.write_bytes(b"GGUF" + struct.pack("<IQ", 3, 1))
    with pytest.raises(ValueError, match="truncated"):
        serving.read_gguf_inventory(path)


def _adapter(name: str, gguf: str) -> ConvertedAdapter:
    return ConvertedAdapter(name, D1, D2, gguf)


def test_adapter_profile_is_a_new_identity_binding_every_adapter_digest() -> None:
    # The base-only CPU serving profile recorded in RES-945 remains unchanged.
    assert PRIMARY_PROFILE.identity == (
        "sha256:d51e18a8df132c470eab739463fbffced394a1692139e2a2d4b820e5686a6192"
    )
    profile = primary_adapter_profile([_adapter("answer-only", D3)])
    assert profile.native == PRIMARY_PROFILE.native
    assert profile.identity != PRIMARY_PROFILE.identity
    assert profile.identity != primary_adapter_profile([_adapter("answer-only", D2)]).identity
    assert profile.identity != primary_adapter_profile([_adapter("worked", D3)]).identity
    assert profile.identity != replace(profile, base_gguf=(*profile.base_gguf[:3], D1)).identity
    for adapters in (
        (),
        (_adapter("a", D3), _adapter("a", D2)),
        (_adapter("a", D3), _adapter("b", D3)),
    ):
        with pytest.raises(ValueError, match="invalid adapter serving profile"):
            primary_adapter_profile(adapters)
    with pytest.raises(ValueError, match="invalid adapter serving profile"):
        replace(profile, version="reason-local-gguf-lora/0.9.0")
    for bad in ("Upper", "has space", "x" * 64, ""):
        with pytest.raises(ValueError, match="converted adapter"):
            _adapter(bad, D3)
    with pytest.raises(ValueError, match="converted adapter"):
        ConvertedAdapter("ok", "short", D2, D3)


def test_frozen_thresholds_and_design_deadline_gate() -> None:
    assert F32_SERVING_THRESHOLDS == EquivalenceThresholds(0.02, 0.01, 0.005, 0.05, 0.95)
    assert Q8_0_SERVING_THRESHOLDS == EquivalenceThresholds(0.5, 0.25, 0.05, 1.0, 0.95)
    assert REASON_DEADLINE_GATE == DeadlineGate(1792, 600.0, 25.0, 3.2)
    for args in (
        (0.02, 0.03, 0.005, 0.05, 0.95),
        (0.02, 0.01, 0.005, 0.03, 0.95),
        (0.02, 0.01, 0.005, 0.05, 1.5),
        (math.nan, 0.01, 0.005, 0.05, 0.95),
        (0.02, 0.01, 0.0, 0.05, 0.95),
    ):
        with pytest.raises(ValueError, match="invalid equivalence thresholds"):
            EquivalenceThresholds(*args)
    # 1,792 tokens at 3.0 tokens/s plus 25 s prefill is 622 s, beyond the 600 s deadline.
    with pytest.raises(ValueError, match="inconsistent"):
        DeadlineGate(1792, 600.0, 25.0, 3.0)
    passing = REASON_DEADLINE_GATE.evaluate(6.3, 12.0, 310.0)
    assert passing["passed"] and passing["projected_capped_seconds"] < 600
    assert not REASON_DEADLINE_GATE.evaluate(3.1, 12.0, 300.0)["checks"]["rate"]
    assert not REASON_DEADLINE_GATE.evaluate(6.3, 26.0, 300.0)["passed"]
    assert not REASON_DEADLINE_GATE.evaluate(6.3, 12.0, 600.5)["passed"]
    assert not REASON_DEADLINE_GATE.evaluate(0.0, 1.0, 1.0)["passed"]
    with pytest.raises(ValueError, match="finite"):
        REASON_DEADLINE_GATE.evaluate(math.inf, 1.0, 1.0)


def _scores(
    target: tuple[int, ...],
    logprobs: tuple[float, ...],
    argmax: tuple[int, ...],
    margins: tuple[float, ...] = (),
) -> TokenScores:
    return TokenScores(target, logprobs, argmax, margins)


def test_equivalence_comparison_applies_every_frozen_threshold() -> None:
    thresholds = F32_SERVING_THRESHOLDS
    target = tuple(range(100))
    native = [_scores(target, (-1.0,) * 100, target, (1.0,) * 100)]
    same = [_scores(target, (-1.001,) * 100, target)]
    assert compare_scores(native, same, thresholds).passed
    spike = [_scores(target, (-1.0,) * 99 + (-1.03,), target)]
    report = compare_scores(native, spike, thresholds)
    assert not report.passed and math.isclose(report.max_abs_logprob, 0.03)
    drift = [_scores(target, (-1.006,) * 100, target)]
    assert not compare_scores(native, drift, thresholds).passed
    flipped = [_scores(target, (-1.0,) * 100, (999, *target[1:]))]
    decisive = compare_scores(native, flipped, thresholds)
    assert not decisive.passed and decisive.decisive_disagreements == 1
    tie_native = [_scores(target, (-1.0,) * 100, target, (0.001,) + (1.0,) * 99)]
    tie = compare_scores(tie_native, flipped, thresholds)
    assert tie.passed and tie.argmax_agreement == 0.99
    many = [_scores(target, (-1.0,) * 100, (*(999,) * 6, *target[6:]))]
    ties = [_scores(target, (-1.0,) * 100, target, (0.001,) * 100)]
    assert not compare_scores(ties, many, thresholds).passed
    with pytest.raises(ValueError, match="aligned"):
        compare_scores(native, [_scores(target[1:], (-1.0,) * 99, target[1:])], thresholds)
    with pytest.raises(ValueError, match="non-finite"):
        compare_scores(native, [_scores(target, (math.nan,) * 100, target)], thresholds)
    with pytest.raises(ValueError, match="aligned"):
        compare_scores([], [], thresholds)


def test_discrimination_and_bitwise_isolation_helpers() -> None:
    target = (1, 2)
    base = [_scores(target, (-1.0, -2.0), target, (1.0, 1.0))]
    moved = [_scores(target, (-1.0, -2.5), target, (1.0, 1.0))]
    assert serving.adapter_is_discriminating(base, moved, F32_SERVING_THRESHOLDS)
    assert not serving.adapter_is_discriminating(base, moved, Q8_0_SERVING_THRESHOLDS)
    assert serving.scores_identical(base, [_scores(target, (-1.0, -2.0), target)])
    assert not serving.scores_identical(base, [_scores(target, (-1.0, -2.0 + 1e-12), target)])


def test_greedy_agreement_only_tolerates_divergence_at_native_near_ties() -> None:
    eos = QWEN17.eos
    thresholds = Q8_0_SERVING_THRESHOLDS
    assert greedy_agreement([5, 6, 151645], [5, 6], (2.0, 2.0, 2.0), eos, thresholds)["passed"]
    near = greedy_agreement([5, 6, 7], [5, 8, 9], (2.0, 0.2, 2.0), eos, thresholds)
    assert near["passed"] and near["matched_prefix"] == 1
    decisive = greedy_agreement([5, 6, 7], [5, 8, 9], (2.0, 2.0, 2.0), eos, thresholds)
    assert not decisive["passed"]
    short = greedy_agreement([5, 6, 7], [5, 6], (2.0, 2.0, 2.0), eos, thresholds)
    assert not short["passed"]
    with pytest.raises(ValueError, match="align"):
        greedy_agreement([5], [5], (), eos, thresholds)


def test_forced_score_parsing_fails_closed() -> None:
    assert token_grammar([12, 7]) == "root ::= <[12]> <[7]>"
    for bad in ([], [-1], [1.5]):
        with pytest.raises(ValueError, match="non-empty"):
            token_grammar(bad)  # type: ignore[arg-type]

    def entry(token: int, value: Any, top: Any = None) -> dict[str, Any]:
        return {
            "id": token,
            "logprob": value,
            "top_logprobs": [{"id": token, "logprob": value}] if top is None else top,
        }

    good = {"completion_probabilities": [entry(12, -0.5), entry(7, -3.25)]}
    scores = parse_forced_scores(good, [12, 7])
    assert scores.logprobs == (-0.5, -3.25) and scores.argmax == (12, 7)
    lowest = -3.4028234663852886e38
    for probabilities in (
        [entry(12, -0.5)],
        [entry(12, -0.5), entry(8, -3.25)],
        [entry(12, -0.5), entry(7, None)],
        [entry(12, -0.5), entry(7, lowest)],
        [entry(12, -0.5), entry(7, -90.0)],
        [entry(12, -0.5), entry(7, 0.5)],
        [entry(12, -0.5), entry(7, -3.25, top=[])],
        # A split UTF-8 token: the server returns one entry fewer than forced tokens.
        [entry(7, -3.25)],
    ):
        with pytest.raises(ValueError):
            parse_forced_scores({"completion_probabilities": probabilities}, [12, 7])


def test_request_scales_are_explicit_for_every_adapter() -> None:
    assert lora_request(("a", "b"), "b") == [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 1.0}]
    assert lora_request(("a", "b"), None) == [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.0}]
    with pytest.raises(ValueError, match="not loaded"):
        lora_request(("a",), "b")
    with pytest.raises(ValueError, match="parse exactly the requested"):
        serving._check_lora_echo(
            {"generation_settings": {"lora": [{"id": 0, "scale": 1.0}]}},
            [{"id": 0, "scale": 0.0}],
        )


def _fixture_profile() -> AdapterServingProfile:
    return AdapterServingProfile(
        Profile(QWEN17),
        ("synthetic", "seed", "base.gguf", D1),
        (_adapter("fixture-a", D2), _adapter("fixture-b", D3)),
    )


class ByteTokenizer:
    """Synthetic byte-level pieces: id < 256 is that byte; other ids are ASCII 'x'."""

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        table = {byte: char for char, byte in serving._BYTE_DECODER.items()}
        return [table[token] if token < 256 else "x" for token in ids]


def test_teacher_forcing_forces_terminal_eos_with_a_logit_bias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _fixture_profile()
    engine = serving.AdapterGguf(profile, ByteTokenizer(), tmp_path / "engine.sock", 1, 0.0, True)
    expected_lora = [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 1.0}]
    calls: list[dict[str, Any]] = []

    def answer(payload: dict[str, Any]) -> dict[str, Any]:
        calls.append(payload)
        forced = (
            [int(part[2:-2]) for part in payload["grammar"].split()[2:]]
            if "grammar" in payload
            else [payload["logit_bias"][0][0]]
        )
        return {
            "generation_settings": {"lora": payload.get("lora")},
            "truncated": False,
            "tokens_evaluated": len(payload["prompt"]),
            "completion_probabilities": [
                {"id": t, "logprob": -0.25, "top_logprobs": [{"id": 300, "logprob": -0.125}]}
                for t in forced
            ],
        }

    monkeypatch.setattr(
        serving.AdapterGguf, "_post", lambda self, payload, timeout: answer(payload)
    )
    scores = engine.teacher_forced([1, 2, 3], [301, 302, 151645], "fixture-b")
    assert scores.logprobs == (-0.25, -0.25, -0.25) and scores.argmax == (300, 300, 300)
    forced, terminal = calls
    assert forced["grammar"] == "root ::= <[301]> <[302]>" and forced["n_predict"] == 2
    assert forced["prompt"] == [1, 2, 3] and forced["lora"] == expected_lora
    assert terminal["prompt"] == [1, 2, 3, 301, 302] and terminal["n_predict"] == 1
    assert terminal["n_probs"] == 1 and terminal["logit_bias"] == [[151645, 1e6]]
    assert terminal["lora"] == expected_lora and "grammar" not in terminal
    assert forced["cache_prompt"] is False and terminal["cache_prompt"] is False
    with pytest.raises(ValueError, match="only terminate"):
        engine.teacher_forced([1], [151643, 302], "fixture-a")
    with pytest.raises(ValueError, match="not loaded"):
        engine.teacher_forced([1], [301], "other")
    # "日" is three bytes; a target ending inside it cannot be scored by the pinned server.
    calls.clear()
    with pytest.raises(serving.SplitUtf8Error, match=r"\[0, 1\]"):
        engine.teacher_forced([1], [0xE6, 0x97, 0xA5, 151645], "fixture-a")
    assert not calls
    control = replace(engine, attached=False)
    monkeypatch.setattr(
        serving.AdapterGguf,
        "_post",
        lambda self, payload, timeout: {**answer(payload), "generation_settings": {}},
    )
    control.teacher_forced([1], [301, 302], None)
    assert calls and "lora" not in calls[-1]
    with pytest.raises(ValueError, match="no adapters"):
        control.teacher_forced([1], [301], "fixture-a")


def test_split_utf8_screen_mirrors_the_pinned_server() -> None:
    # Bytes of the Qwen3 pieces for "日本語の単位" (ids 101059 102819 15767 10996 246 24156).
    pieces = [
        "日本".encode(),
        "語".encode(),
        "の".encode(),
        "単".encode()[:2],
        "単".encode()[2:],
        "位".encode(),
    ]
    assert serving.utf8_dropped_positions(pieces) == [3]
    assert serving.utf8_dropped_positions([b"m", "²".encode(), "µ".encode()]) == []
    assert serving.utf8_dropped_positions(["🙂".encode()[:3], "🙂".encode()[3:]]) == [0]
    assert serving.utf8_dropped_positions([b"\xf0", b"\x9f", b"\x99", b"\x82"]) == [0, 1, 2]
    tokenizer = ByteTokenizer()
    assert serving.token_bytes(tokenizer, [0xE6, 301]) == [b"\xe6", b"x"]
    serving.screen_fixed_sequences(tokenizer, [([1], [301, 151645])], QWEN17.eos)
    with pytest.raises(serving.SplitUtf8Error, match="sequence 1"):
        serving.screen_fixed_sequences(
            tokenizer, [([1], [301]), ([1], [0xE6, 0x97, 151645])], QWEN17.eos
        )


def test_server_launch_loads_adapters_at_zero_scale_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = tmp_path / "llama-server"
    weights = tmp_path / "base.gguf"
    first = tmp_path / "a.gguf"
    second = tmp_path / "b.gguf"
    for path in (binary, weights, first, second):
        path.write_bytes(f"synthetic {path.name}".encode())
    profile = AdapterServingProfile(
        Profile(QWEN17),
        ("synthetic", "seed", weights.name, digest(weights)),
        (_adapter("fixture-a", digest(first)), _adapter("fixture-b", digest(second))),
    )
    monkeypatch.setattr(serving, "LLAMA_BINARY_SHA256", digest(binary))
    monkeypatch.setattr(serving, "load_tokenizer", lambda *_: "tokenizer")
    launched: list[list[str]] = []

    class Process:
        pid = 321
        stopped = False

        def poll(self) -> int | None:
            return 0 if self.stopped else None

        def terminate(self) -> None:
            self.stopped = True

        def wait(self, *, timeout: int) -> int:
            return 0

    def start(argv: list[str], **kwargs: Any) -> Process:
        launched.append(argv)
        Path(argv[argv.index("--host") + 1]).touch()
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        return Process()

    monkeypatch.setattr(
        serving, "subprocess", SimpleNamespace(Popen=start, DEVNULL=-3, TimeoutExpired=TimeoutError)
    )
    monkeypatch.setattr(serving, "_request", lambda *_: {"status": "ok"})
    inventory = [
        {"id": 0, "path": str(first.resolve()), "scale": 0.0, "task_name": ""},
        {"id": 1, "path": str(second.resolve()), "scale": 0.0, "task_name": ""},
    ]
    monkeypatch.setattr(serving, "_request_list", lambda *_: inventory)
    with serving.open_adapter_gguf(tmp_path, weights, [first, second], binary, profile) as engine:
        assert engine.adapter_names == ("fixture-a", "fixture-b")
    argv = launched[-1]
    assert "--lora-init-without-apply" not in argv and "--lora" not in argv
    loads = [argv[index + 1] for index, item in enumerate(argv) if item == "--lora-scaled"]
    assert loads == [f"{first.resolve()}:0", f"{second.resolve()}:0"]
    assert {"--offline", "--no-ui", "--no-op-offload", "--no-context-shift"} <= set(argv)
    with serving.open_adapter_gguf(
        tmp_path, weights, [first, second], binary, profile, attach=False
    ) as control:
        assert control.adapter_names == ()
    assert "--lora-scaled" not in launched[-1]
    # A server that reports a non-zero default scale would apply adapters to bare requests.
    inventory[1]["scale"] = 1.0
    process_count = len(launched)
    with pytest.raises(ValueError, match="inventory differs"):
        with serving.open_adapter_gguf(tmp_path, weights, [first, second], binary, profile):
            pytest.fail("unverified adapter inventory served")
    assert len(launched) == process_count + 1
    with pytest.raises(ValueError, match="align"):
        with serving.open_adapter_gguf(tmp_path, weights, [first], binary, profile):
            pytest.fail("misaligned adapters served")
    second.write_bytes(b"drifted adapter")
    with pytest.raises(ValueError, match="artifact drift"):
        with serving.open_adapter_gguf(tmp_path, weights, [first, second], binary, profile):
            pytest.fail("drifted adapter served")


def test_pinned_source_verification_is_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in (serving.LORA_CONVERTER, serving.BASE_CONVERTER):
        (tmp_path / name).write_bytes(b"synthetic converter")
    monkeypatch.setattr(serving, "LORA_CONVERTER_SHA256", digest(tmp_path / serving.LORA_CONVERTER))
    monkeypatch.setattr(serving, "BASE_CONVERTER_SHA256", digest(tmp_path / serving.BASE_CONVERTER))
    state = {"head": LLAMA_REVISION, "status": ""}

    def run(argv: list[str], **_: Any) -> Any:
        output = state["head"] if "rev-parse" in argv else state["status"]
        return SimpleNamespace(returncode=0, stdout=output + "\n")

    monkeypatch.setattr(subprocess, "run", run)
    serving.verify_llama_source(tmp_path)
    state["status"] = "?? conversion/__pycache__/x.pyc"
    with pytest.raises(ValueError, match="pinned clean revision"):
        serving.verify_llama_source(tmp_path)
    state.update(status="", head="0" * 40)
    with pytest.raises(ValueError, match="pinned clean revision"):
        serving.verify_llama_source(tmp_path)
    state["head"] = LLAMA_REVISION
    (tmp_path / serving.LORA_CONVERTER).write_bytes(b"patched converter")
    with pytest.raises(ValueError, match="converter drift"):
        serving.verify_llama_source(tmp_path)


def _peft_directory(root: Path, candidate_hash: str) -> Path:
    directory = root / "adapter"
    directory.mkdir()
    (directory / "adapter_config.json").write_text(json.dumps(_config()))
    header = json.dumps(_tensors()).encode()
    (directory / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    (directory / "metadata.json").write_text(
        json.dumps(
            {
                "identity": {"native_initialization": candidate_hash},
                "adapter_sha256": digest(directory / "adapter_model.safetensors"),
            }
        )
    )
    return directory


def test_conversion_stages_only_base_config_and_records_digests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text(json.dumps(GEOMETRY))
    (snapshot / "model.safetensors").write_bytes(b"synthetic weights that must never be staged")
    candidate = replace(
        QWEN17, artifacts=tuple(sorted((p.name, digest(p)) for p in snapshot.iterdir()))
    )
    native = Profile(candidate)
    adapter = _peft_directory(tmp_path, canonical_hash(candidate))
    monkeypatch.setattr(serving, "verify_llama_source", lambda _: None)
    seen: dict[str, Any] = {}

    def run(argv: list[str], **kwargs: Any) -> Any:
        base = Path(argv[argv.index("--base") + 1])
        seen["base_files"] = sorted(p.name for p in base.iterdir())
        seen["argv"] = argv
        seen["env"] = kwargs["env"]
        _gguf(Path(argv[argv.index("--outfile") + 1]), LORA_METADATA, _lora_inventory())
        return SimpleNamespace(returncode=0, stderr=b"")

    monkeypatch.setattr(subprocess, "run", run)
    output = tmp_path / "adapter.gguf"
    receipt = serving.convert_adapter(
        adapter, snapshot, native, tmp_path, Path(sys.executable), output, name="worked"
    )
    assert seen["base_files"] == ["config.json"]
    assert seen["argv"][1] == "-B" and seen["argv"][seen["argv"].index("--outtype") + 1] == "f32"
    assert seen["env"]["HF_HUB_OFFLINE"] == "1" and seen["env"]["PYTHONDONTWRITEBYTECODE"] == "1"
    assert receipt.adapter.gguf_sha256 == digest(output)
    assert receipt.adapter.peft_weights_sha256 == digest(adapter / "adapter_model.safetensors")
    assert receipt.native_initialization == canonical_hash(candidate)
    with pytest.raises(ValueError, match="new file"):
        serving.convert_adapter(
            adapter, snapshot, native, tmp_path, Path(sys.executable), output, name="worked"
        )
    output.unlink()
    metadata = json.loads((adapter / "metadata.json").read_text())
    (adapter / "metadata.json").write_text(
        json.dumps({**metadata, "identity": {"native_initialization": "sha256:" + "0" * 64}})
    )
    with pytest.raises(ValueError, match="not trained from this pinned base"):
        serving.convert_adapter(
            adapter, snapshot, native, tmp_path, Path(sys.executable), output, name="worked"
        )
    (adapter / "metadata.json").write_text(json.dumps(metadata))
    (adapter / "README.md").write_text("model card")
    with pytest.raises(ValueError, match="checkpoint authority files"):
        serving.convert_adapter(
            adapter, snapshot, native, tmp_path, Path(sys.executable), output, name="worked"
        )
    (adapter / "README.md").unlink()
    (adapter / "adapter_config.json").write_text(json.dumps(_config(use_rslora=True)))
    with pytest.raises(ValueError, match="contract"):
        serving.convert_adapter(
            adapter, snapshot, native, tmp_path, Path(sys.executable), output, name="worked"
        )
    assert not output.exists()


def test_peak_rss_reads_procfs_high_water_mark() -> None:
    if not Path(f"/proc/{os.getpid()}/status").exists():
        pytest.skip("procfs is unavailable")
    assert serving.peak_rss_bytes(os.getpid()) > 1_000_000


PINNED_FIXTURE_SECTIONS_SHA256 = "130ddec78c86dea3dd66bd55ea84e1e3539a8c35e188035f7399d37a60774235"
INTEGRATION = (
    "DYNAMISLM_REASON_RUNTIME",
    "DYNAMISLM_LLAMA_SOURCE",
    "DYNAMISLM_LLAMA_BINARY",
    "DYNAMISLM_QWEN_TOKENIZER",
)


@pytest.mark.skipif(
    any(not os.environ.get(name) for name in INTEGRATION),
    reason="opt-in: set " + ", ".join(INTEGRATION) + " to the pinned runtime and llama.cpp",
)
def test_tiny_fixture_adapter_serving_qualification_end_to_end(tmp_path: Path) -> None:
    """Synthetic tiny-fixture qualification only; it never loads real model weights."""
    repository = Path(__file__).resolve().parents[1]
    env = {
        "PATH": os.defpath,
        "PYTHONPATH": f"{repository}{os.pathsep}{repository / 'src'}",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    git = shutil.which("git")
    assert git is not None
    env["PATH"] = f"{Path(git).parent}{os.pathsep}{env['PATH']}"
    completed = subprocess.run(
        [
            os.environ["DYNAMISLM_REASON_RUNTIME"],
            "-m",
            "projects.reason.adapter_qualification",
            "--llama-source",
            os.environ["DYNAMISLM_LLAMA_SOURCE"],
            "--llama-binary",
            os.environ["DYNAMISLM_LLAMA_BINARY"],
            "--tokenizer-directory",
            os.environ["DYNAMISLM_QWEN_TOKENIZER"],
            "--workdir",
            str(tmp_path / "qualification"),
        ],
        cwd=repository,
        env=env,
        capture_output=True,
        timeout=3600,
        check=False,
    )
    # Exit 0 means every tier passed; exit 1 means a frozen gate failed (reported, not
    # hidden). Any other exit, or a missing report, is a mechanical failure.
    assert completed.returncode in (0, 1), completed.stderr.decode(errors="replace")[-4000:]
    report = json.loads(completed.stdout)
    assert report["passed"] is (completed.returncode == 0)
    assert report["mechanics_passed"] is True
    # The F32 tier checks conversion and LoRA application and must pass in full.
    assert report["tiers"]["f32"]["passed"] is True
    for tier in ("f32", "q8_0"):
        result = report["tiers"][tier]
        assert all(result["isolation"].values())
        assert all(result["adapter_is_discriminating"].values())
        assert result["deadline"]["passed"] is True
        assert result["finite"] is True
        assert all(item["passed"] for item in result["greedy"].values())
    # The recorded Q8_0 verdict on this synthetic fixture fails the frozen thresholds.
    assert not any(item["passed"] for item in report["tiers"]["q8_0"]["equivalence"].values())
    # Pin the equivalence, isolation and greedy sections so drift in either direction is
    # caught. Recorded on the pinned GGML_NATIVE x86_64 build of 2026-12-16 (commit
    # 0a59041a); a different CPU or build may legitimately change these bits and must then
    # be re-recorded deliberately, never to obtain a pass.
    sections = {
        tier: {key: report["tiers"][tier][key] for key in ("equivalence", "isolation", "greedy")}
        for tier in ("f32", "q8_0")
    }
    assert hashlib.sha256(json.dumps(sections, sort_keys=True).encode()).hexdigest() == (
        PINNED_FIXTURE_SECTIONS_SHA256
    )
