"""End-to-end engineering qualification of adapter serving on the synthetic tiny fixture.

Run under the pinned model runtime with the pinned llama.cpp source and server binary:

    python -m projects.reason.adapter_qualification \\
        --llama-source <pinned llama.cpp checkout> --llama-binary <pinned llama-server> \\
        --tokenizer-directory <pinned Qwen3 snapshot, tokenizer files only are read> \\
        --workdir <new directory outside Git>

It never loads real model weights. It prints one JSON report on stdout.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any

from dynamislm.serialization import canonical_data
from projects.action.inference.a03_model_core import digest
from projects.reason import adapter_fixture as fixture
from projects.reason.adapter_serving import (
    F32_SERVING_THRESHOLDS,
    Q8_0_SERVING_THRESHOLDS,
    AdapterGguf,
    AdapterServingProfile,
    DeadlineGate,
    EquivalenceThresholds,
    TokenScores,
    adapter_is_discriminating,
    compare_scores,
    convert_adapter,
    greedy_agreement,
    max_abs_difference,
    native_teacher_forced,
    open_adapter_gguf,
    scores_identical,
    screen_fixed_sequences,
    verify_llama_source,
)
from projects.reason.gguf_profile import LLAMA_BINARY_SHA256
from projects.reason.local_profile import _generate, load_local

ADAPTERS = (("fixture-a", 9471), ("fixture-b", 9472))
# The RES-947 design gate (1,792 tokens, 600 s, 25 s prefill, 3.2 tokens/s) scaled to the
# tiny fixture: same structure, cap/rate + prefill <= deadline, fixed before measurement.
FIXTURE_DEADLINE_GATE = DeadlineGate(
    cap_tokens=256,
    deadline_seconds=10.0,
    prefill_allowance_seconds=1.0,
    min_decode_tokens_per_second=32.0,
)
GREEDY_TOKENS = 32
TIERS: tuple[tuple[str, EquivalenceThresholds], ...] = (
    ("f32", F32_SERVING_THRESHOLDS),
    ("q8_0", Q8_0_SERVING_THRESHOLDS),
)


def _served(
    engine: AdapterGguf,
    sequences: tuple[tuple[list[int], list[int]], ...],
    adapter: str | None,
) -> list[TokenScores]:
    return [engine.teacher_forced(prefix, target, adapter) for prefix, target in sequences]


def _unscaled(
    engine: AdapterGguf, sequences: tuple[tuple[list[int], list[int]], ...]
) -> list[TokenScores]:
    """Requests that omit the lora field entirely must fall back to global scale 0."""
    bare = replace(engine, attached=False)
    return [bare.teacher_forced(prefix, target, None) for prefix, target in sequences]


def _delta_difference(
    native: dict[str | None, list[TokenScores]],
    served: dict[str | None, list[TokenScores]],
    name: str,
) -> dict[str, float]:
    differences = [
        abs((na - nb) - (sa - sb))
        for n_a, n_b, s_a, s_b in zip(
            native[name], native[None], served[name], served[None], strict=True
        )
        for na, nb, sa, sb in zip(
            n_a.logprobs, n_b.logprobs, s_a.logprobs, s_b.logprobs, strict=True
        )
    ]
    return {
        "max_abs": max(differences),
        "mean_abs": math.fsum(differences) / len(differences),
    }


_GGUF_TO_HF = {
    "attn_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}


def _gguf_weights(path: Path, llama_source: Path) -> dict[str, Any]:
    """Dequantize a fixture base GGUF to HF-named FP32 arrays with the pinned gguf-py."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str((llama_source / "gguf-py").resolve()))
    try:
        gguf = import_module("gguf")
        reader = gguf.GGUFReader(str(path))
        out: dict[str, Any] = {}
        for tensor in reader.tensors:
            name = tensor.name
            if name == "token_embd.weight":
                key = "model.embed_tokens.weight"
            elif name == "output_norm.weight":
                key = "model.norm.weight"
            else:
                block, layer, short, suffix = name.split(".")
                if block != "blk" or suffix != "weight" or short not in _GGUF_TO_HF:
                    raise ValueError(f"unmapped GGUF tensor {name}")
                key = f"model.layers.{layer}.{_GGUF_TO_HF[short]}.weight"
            out[key] = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
        return out
    finally:
        sys.path.remove(str((llama_source / "gguf-py").resolve()))


def _load_weights(model: Any, weights: dict[str, Any]) -> None:
    torch = import_module("torch")
    state = model.state_dict()
    expected = {key for key in state if key != "lm_head.weight"}
    if set(weights) != expected:
        raise ValueError("dequantized GGUF tensors do not cover the native model")
    with torch.no_grad():
        for key, array in weights.items():
            tensor = torch.from_numpy(array.copy()).to(torch.float32)
            if tuple(tensor.shape) != tuple(state[key].shape):
                raise ValueError(f"dequantized tensor shape differs: {key}")
            state[key].copy_(tensor)


def _dequantized_control(
    native: dict[str | None, list[TokenScores]],
    dequantized: dict[str | None, list[TokenScores]],
    served: dict[str | None, list[TokenScores]],
    thresholds: EquivalenceThresholds,
    names: tuple[str, ...],
) -> dict[str, Any]:
    """Split the Q8_0 drift into weight quantization and the served runtime (not a gate)."""
    out: dict[str, Any] = {}
    for label in (None, *names):
        key = label or "base"
        out[key] = {
            "native_fp32_vs_native_dequantized_q8_0": canonical_data(
                compare_scores(native[label], dequantized[label], thresholds)
            ),
            "native_dequantized_q8_0_vs_served_q8_0": canonical_data(
                compare_scores(dequantized[label], served[label], thresholds)
            ),
        }
    return out


def _all_finite(scores: list[TokenScores]) -> bool:
    return all(math.isfinite(value) for score in scores for value in score.logprobs)


def qualify(
    llama_source: Path,
    binary: Path,
    tokenizer_directory: Path,
    workdir: Path,
) -> dict[str, Any]:
    started = time.monotonic()
    verify_llama_source(llama_source)
    if digest(binary) != LLAMA_BINARY_SHA256:
        raise ValueError("llama-server differs from the pinned binary")
    interpreter = Path(sys.executable)
    workdir.mkdir(mode=0o700)
    base = fixture.build_base(tokenizer_directory, workdir / "base")
    adapter_dirs = {
        name: fixture.build_adapter(base, workdir / f"peft-{name}", seed) for name, seed in ADAPTERS
    }
    receipts = {
        name: convert_adapter(
            directory,
            base.directory,
            base.profile,
            llama_source,
            interpreter,
            workdir / f"{name}.gguf",
            name=name,
        )
        for name, directory in adapter_dirs.items()
    }
    names = tuple(name for name, _ in ADAPTERS)
    adapters = tuple(receipts[name].adapter for name in names)
    gguf_bases = {tier: workdir / f"base-{tier}.gguf" for tier, _ in TIERS}
    base_digests = {
        tier: fixture.convert_base(base, llama_source, interpreter, path, tier)
        for tier, path in gguf_bases.items()
    }

    # Native FP32 references (PEFT for adapters, adapters disabled for the base).
    peft = import_module("peft")
    tokenizer, model = load_local(base.directory, base.profile)
    sequences = fixture.fixture_sequences(tokenizer, base.profile)
    screen_fixed_sequences(tokenizer, sequences, base.candidate.eos)
    wrapped = peft.PeftModel.from_pretrained(
        model, str(adapter_dirs[names[0]]), adapter_name=names[0]
    )
    for name in names[1:]:
        wrapped.load_adapter(str(adapter_dirs[name]), adapter_name=name)
    wrapped.eval()
    native: dict[str | None, list[TokenScores]] = {}
    native_greedy: dict[str | None, tuple[list[int], tuple[float, ...]]] = {}
    greedy_prefix = sequences[0][0]

    def native_run(label: str | None) -> None:
        native[label] = [native_teacher_forced(wrapped, p, t) for p, t in sequences]
        generated = _generate(
            wrapped, tokenizer, base.profile, greedy_prefix, max_new_tokens=GREEDY_TOKENS
        )["token_ids"]
        native_greedy[label] = (
            generated,
            native_teacher_forced(wrapped, greedy_prefix, generated).margins,
        )

    with wrapped.disable_adapter():
        native_run(None)
    for name in names:
        wrapped.set_adapter(name)
        native_run(name)
    native_peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

    # Direct control for the Q8_0 tier (diagnostic, added after the first comparison):
    # native FP32 + PEFT on base weights dequantized from the fixture Q8_0 GGUF. The F32
    # GGUF must dequantize to the native weights exactly, which validates the mapping.
    reference = import_module("safetensors.numpy").load_file(
        str(base.directory / "model.safetensors")
    )
    for key, array in _gguf_weights(gguf_bases["f32"], llama_source).items():
        if not (array == reference[key]).all():
            raise ValueError(f"F32 GGUF does not round-trip the native weight {key}")
    _, dequantized_model = load_local(base.directory, base.profile)
    _load_weights(dequantized_model, _gguf_weights(gguf_bases["q8_0"], llama_source))
    dequantized = peft.PeftModel.from_pretrained(
        dequantized_model, str(adapter_dirs[names[0]]), adapter_name=names[0]
    )
    for name in names[1:]:
        dequantized.load_adapter(str(adapter_dirs[name]), adapter_name=name)
    dequantized.eval()
    native_dequantized: dict[str | None, list[TokenScores]] = {}
    with dequantized.disable_adapter():
        native_dequantized[None] = [native_teacher_forced(dequantized, p, t) for p, t in sequences]
    for name in names:
        dequantized.set_adapter(name)
        native_dequantized[name] = [native_teacher_forced(dequantized, p, t) for p, t in sequences]

    tiers: dict[str, Any] = {}
    for tier, thresholds in TIERS:
        profile = AdapterServingProfile(
            base.profile,
            (
                fixture.FIXTURE_MODEL,
                base.candidate.revision,
                gguf_bases[tier].name,
                base_digests[tier],
            ),
            adapters,
        )
        files = [workdir / f"{name}.gguf" for name in names]
        with open_adapter_gguf(
            base.directory, gguf_bases[tier], files, binary, profile, attach=False
        ) as control:
            control_scores = _served(control, sequences, None)
            control_greedy = control.complete(greedy_prefix, GREEDY_TOKENS, None)["token_ids"]
            control_rss = control.peak_rss_bytes()
        with open_adapter_gguf(base.directory, gguf_bases[tier], files, binary, profile) as engine:
            load_seconds = engine.load_seconds
            served: dict[str | None, list[TokenScores]] = {}
            served[names[0]] = _served(engine, sequences, names[0])
            served[names[1]] = _served(engine, sequences, names[1])
            repeat_first = _served(engine, sequences, names[0])
            served[None] = _served(engine, sequences, None)
            unscaled = _unscaled(engine, sequences)
            repeat_second = _served(engine, sequences, names[1])
            scoring_rss = engine.peak_rss_bytes()
            # After the RSS reading: these diagnostics request the full vocabulary.
            terminal_prefix, terminal_target = sequences[0]
            normalizer = {
                (label or "base"): engine.normalizer_diagnostic(
                    [*terminal_prefix, *terminal_target[:-1]], label, terminal_target[-1]
                )
                for label in (None, names[0])
            }
        # Serving memory and speed are measured on a fresh adapter server that never answers
        # full-vocabulary scoring requests, whose JSON responses dominate the scoring RSS.
        with open_adapter_gguf(base.directory, gguf_bases[tier], files, binary, profile) as engine:
            load_seconds = engine.load_seconds
            greedy: dict[str, Any] = {}
            served_greedy: dict[str | None, list[int]] = {}
            for label in (None, *names):
                first = engine.complete(greedy_prefix, GREEDY_TOKENS, label)["token_ids"]
                served_greedy[label] = first
                again = engine.complete(greedy_prefix, GREEDY_TOKENS, label)["token_ids"]
                tokens, margins = native_greedy[label]
                greedy[label or "base"] = {
                    **greedy_agreement(tokens, first, margins, base.candidate.eos, thresholds),
                    "repeat_identical": first == again,
                }
            gate = FIXTURE_DEADLINE_GATE
            # Prefill is measured at the frozen maximum prompt length (prompt_limit).
            longest = (greedy_prefix * (base.profile.prompt_limit // len(greedy_prefix) + 1))[
                : base.profile.prompt_limit
            ]
            probe = engine.complete(longest, gate.cap_tokens, names[0], length_probe=True)
            probe["prompt_tokens"] = len(longest)
            deadline = gate.evaluate(
                probe["decode_tokens_per_second"], probe["prompt_seconds"], probe["wall_seconds"]
            )
            server_rss = engine.peak_rss_bytes()
        equivalence = {
            (label or "base"): compare_scores(native[label], served[label], thresholds)
            for label in (None, *names)
        }
        isolation = {
            "zero_scale_equals_base_only_server": scores_identical(served[None], control_scores),
            "omitted_lora_field_equals_base_only_server": scores_identical(
                unscaled, control_scores
            ),
            "repeat_first_adapter_identical": scores_identical(served[names[0]], repeat_first),
            "repeat_second_adapter_identical": scores_identical(served[names[1]], repeat_second),
            "adapters_differ_from_each_other": max_abs_difference(
                served[names[0]], served[names[1]]
            )
            > thresholds.max_abs_logprob,
            "adapter_changes_served_output": all(
                max_abs_difference(served[name], served[None]) > thresholds.max_abs_logprob
                for name in names
            ),
            "zero_scale_greedy_equals_base_only_server": served_greedy[None] == control_greedy,
        }
        discriminating = {
            name: adapter_is_discriminating(native[None], native[name], thresholds)
            for name in names
        }
        finite = all(
            _all_finite(scores) for scores in (*served.values(), repeat_first, repeat_second)
        )
        mechanics = (
            all(isolation.values())
            and all(discriminating.values())
            and all(item["repeat_identical"] for item in greedy.values())
            and deadline["passed"]
            and finite
        )
        tier_passed = (
            all(report.passed for report in equivalence.values())
            and all(isolation.values())
            and all(discriminating.values())
            and all(item["passed"] and item["repeat_identical"] for item in greedy.values())
            and deadline["passed"]
            and finite
        )
        tiers[tier] = {
            "profile_identity": profile.identity,
            "base_gguf_sha256": base_digests[tier],
            "thresholds": canonical_data(thresholds),
            "equivalence": {key: canonical_data(value) for key, value in equivalence.items()},
            "adapter_effect_native_max_abs": {
                name: max_abs_difference(native[None], native[name]) for name in names
            },
            "adapter_is_discriminating": discriminating,
            "isolation": isolation,
            "greedy": greedy,
            "finite": finite,
            "deadline": canonical_data({**deadline, "gate": deadline["gate"]}),
            "length_probe": {key: probe[key] for key in probe if key != "token_ids"},
            "server_load_seconds": load_seconds,
            "serving_server_peak_rss_bytes": server_rss,
            "scoring_server_peak_rss_bytes": scoring_rss,
            "softmax_normalizer_diagnostic": normalizer,
            "post_hoc_not_gating": {
                "dequantized_q8_0_control": _dequantized_control(
                    native, native_dequantized, served, thresholds, names
                )
                if tier == "q8_0"
                else None,
                # Added after the first run: adapter-minus-base delta errors. Not a gate.
                **{
                    f"adapter_delta_{name}": _delta_difference(native, served, name)
                    for name in names
                },
            },
            "control_scoring_server_peak_rss_bytes": control_rss,
            "mechanics_passed": mechanics,
            "passed": tier_passed,
        }
    return {
        "fixture": {
            "model": fixture.FIXTURE_MODEL,
            "candidate_artifacts": base.candidate.artifacts,
            "native_profile_identity": base.profile.identity,
            "sequences": [(len(p), len(t)) for p, t in sequences],
            "target_tokens": sum(len(t) for _, t in sequences),
        },
        "conversions": {
            name: {
                "adapter": canonical_data(receipt.adapter),
                "base_config_sha256": receipt.base_config_sha256,
                "native_initialization": receipt.native_initialization,
                "converter": list(receipt.converter),
                "outtype": receipt.outtype,
                "seconds": receipt.seconds,
                "gguf_metadata": receipt.gguf_metadata,
            }
            for name, receipt in receipts.items()
        },
        "native_peak_rss_bytes": native_peak_rss,
        "tiers": tiers,
        "seconds": time.monotonic() - started,
        "mechanics_passed": all(item["mechanics_passed"] for item in tiers.values()),
        "passed": all(item["passed"] for item in tiers.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-source", type=Path, required=True)
    parser.add_argument("--llama-binary", type=Path, required=True)
    parser.add_argument("--tokenizer-directory", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    args = parser.parse_args(argv)
    report = qualify(args.llama_source, args.llama_binary, args.tokenizer_directory, args.workdir)
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
