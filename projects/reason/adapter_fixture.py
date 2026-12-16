"""Synthetic tiny Qwen3 fixtures for engineering qualification of adapter serving.

Everything built here is synthetic: a randomly initialized two-layer Qwen3-architecture
model with a fixed seed, and fixed-seed PEFT LoRA adapters with the Reason SFT LoRA
contract. Only the pinned Qwen3 tokenizer files (no weights) are reused, because the
pinned GGUF converter recognizes the tokenizer by its pre-tokenizer fingerprint. These
fixtures qualify mechanics only; they carry no scientific or capability claim.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

from dynamislm.serialization import canonical_hash
from projects.action.inference.a03_model_core import digest
from projects.reason.adapter_serving import (
    REASON_LORA,
    _converter_environment,
    verify_llama_source,
)
from projects.reason.local_profile import QWEN17, Candidate, Profile

FIXTURE_MODEL = "synthetic/reason-tiny-qwen3-fixture"
FIXTURE_SEED = 947
# The pinned Qwen3 tokenizer files; their digests are the frozen QWEN17 pins.
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")
TINY_CONFIG: dict[str, Any] = {
    "architectures": ["Qwen3ForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 151643,
    "eos_token_id": 151645,
    "head_dim": 16,
    "hidden_act": "silu",
    "hidden_size": 64,
    "initializer_range": 0.2,
    "intermediate_size": 128,
    "max_position_embeddings": 4096,
    "max_window_layers": 2,
    "model_type": "qwen3",
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-06,
    "rope_scaling": None,
    "rope_theta": 1000000,
    "sliding_window": None,
    "tie_word_embeddings": True,
    "torch_dtype": "float32",
    "use_cache": True,
    "use_sliding_window": False,
    "vocab_size": 151936,
}
# Fixture-only calibration so that a random two-layer model has non-degenerate
# next-token distributions and a visible adapter effect. Fixed before any comparison.
EMBEDDING_STD = 0.5
LORA_B_STD = 0.5
_SENTENCEPIECE_SHIM = (
    "class SentencePieceProcessor:\n"
    "    def __init__(self, *args, **kwargs):\n"
    "        raise RuntimeError('synthetic fixture shim: sentencepiece is not available')\n"
)


@dataclass(frozen=True)
class FixtureBase:
    directory: Path
    candidate: Candidate

    @property
    def profile(self) -> Profile:
        return Profile(self.candidate)


def _require_synthetic_destination(path: Path) -> None:
    repository = Path(__file__).resolve().parents[2]
    resolved = path.resolve()
    if resolved == repository or repository in resolved.parents:
        raise ValueError("synthetic model fixtures must be written outside Git")
    if path.exists():
        raise ValueError("fixture destination already exists")


def build_base(tokenizer_directory: Path, destination: Path) -> FixtureBase:
    """Write a fixed-seed random tiny Qwen3 base with the pinned tokenizer files."""
    _require_synthetic_destination(destination)
    for name in TOKENIZER_FILES:
        source = tokenizer_directory / name
        if (
            source.is_symlink()
            or not source.is_file()
            or digest(source) != dict(QWEN17.artifacts)[name]
        ):
            raise ValueError(f"pinned tokenizer file drift: {name}")
    torch = import_module("torch")
    transformers = import_module("transformers")
    destination.mkdir(mode=0o700, parents=True)
    for name in TOKENIZER_FILES:
        shutil.copyfile(tokenizer_directory / name, destination / name)
    torch.manual_seed(FIXTURE_SEED)
    config = transformers.Qwen3Config(
        **{k: v for k, v in TINY_CONFIG.items() if k != "architectures"}
    )
    config.architectures = TINY_CONFIG["architectures"]
    model = transformers.Qwen3ForCausalLM(config).to(torch.float32).eval()
    with torch.no_grad():
        generator = torch.Generator().manual_seed(FIXTURE_SEED)
        embedding = model.get_input_embeddings().weight
        embedding.copy_(torch.randn(embedding.shape, generator=generator) * EMBEDDING_STD)
    if model.get_output_embeddings().weight.data_ptr() != embedding.data_ptr():
        raise ValueError("fixture must tie input and output embeddings like Qwen3-1.7B")
    model.save_pretrained(destination, safe_serialization=True)
    generation = destination / "generation_config.json"
    if generation.exists():
        generation.unlink()
    artifacts = tuple(sorted((path.name, digest(path)) for path in destination.iterdir()))
    candidate = Candidate(
        FIXTURE_MODEL,
        f"synthetic-seed-{FIXTURE_SEED}",
        "qwen3",
        artifacts,
        QWEN17.eos,
        QWEN17.pad,
        license="synthetic-fixture",
    )
    return FixtureBase(destination, candidate)


def build_adapter(base: FixtureBase, destination: Path, seed: int) -> Path:
    """Write a fixed-seed PEFT LoRA with the Reason SFT contract and non-zero B matrices."""
    _require_synthetic_destination(destination)
    torch = import_module("torch")
    transformers = import_module("transformers")
    peft = import_module("peft")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        str(base.directory), local_files_only=True, torch_dtype=torch.float32
    )
    torch.manual_seed(seed)
    wrapped = peft.get_peft_model(
        model,
        peft.LoraConfig(
            task_type=peft.TaskType.CAUSAL_LM,
            r=REASON_LORA.rank,
            lora_alpha=REASON_LORA.alpha,
            lora_dropout=REASON_LORA.dropout,
            target_modules=list(REASON_LORA.target_modules),
            bias="none",
        ),
    )
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in sorted(wrapped.named_parameters()):
            if "lora_B" in name:
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * LORA_B_STD)
    wrapped.peft_config["default"].base_model_name_or_path = FIXTURE_MODEL
    stage = destination.parent / f".{destination.name}.writing"
    wrapped.save_pretrained(stage, safe_serialization=True)
    destination.mkdir(mode=0o700)
    shutil.copyfile(stage / "adapter_model.safetensors", destination / "adapter_model.safetensors")
    # PEFT serializes target_modules from a set; sort it so fixture bytes are reproducible.
    config = json.loads((stage / "adapter_config.json").read_text())
    config["target_modules"] = sorted(config["target_modules"])
    (destination / "adapter_config.json").write_text(json.dumps(config, indent=2, sort_keys=True))
    shutil.rmtree(stage)
    metadata = {
        "identity": {"native_initialization": canonical_hash(base.candidate)},
        "adapter_sha256": digest(destination / "adapter_model.safetensors"),
        "synthetic_fixture_seed": seed,
    }
    (destination / "metadata.json").write_text(json.dumps(metadata, sort_keys=True) + "\n")
    return destination


def convert_base(
    base: FixtureBase,
    llama_source: Path,
    interpreter: Path,
    output: Path,
    outtype: str,
) -> str:
    """Convert the synthetic base with the pinned HF-to-GGUF converter; return its digest."""
    if outtype not in ("f32", "q8_0") or output.exists():
        raise ValueError("fixture base conversion requires a new f32 or q8_0 output")
    verify_llama_source(llama_source)
    with tempfile.TemporaryDirectory(prefix="reason-fixture-shim-") as shim:
        # The pinned Qwen converter imports sentencepiece before it discovers that a BPE
        # tokenizer has no tokenizer.model, then falls back to the GPT-2 BPE path. This
        # fixture-only shim satisfies that import and fails closed if it is ever used.
        (Path(shim) / "sentencepiece.py").write_text(_SENTENCEPIECE_SHIM)
        env = _converter_environment(llama_source)
        env["PYTHONPATH"] = f"{shim}{os.pathsep}{env['PYTHONPATH']}"
        completed = subprocess.run(
            [
                str(interpreter),
                "-B",
                str(llama_source / "convert_hf_to_gguf.py"),
                "--outtype",
                outtype,
                "--outfile",
                str(output),
                str(base.directory),
            ],
            cwd=output.parent,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=600,
            check=False,
        )
    if completed.returncode != 0 or not output.is_file():
        sys.stderr.write(completed.stderr.decode(errors="replace")[-4000:])
        raise RuntimeError("pinned base converter failed on the synthetic fixture")
    verify_llama_source(llama_source)
    return digest(output)


def fixture_sequences(tokenizer: Any, profile: Profile) -> tuple[tuple[list[int], list[int]], ...]:
    """Fixed synthetic prompt/target pairs, rendered through the Reason serving boundary."""
    from projects.reason.local_profile import aligned_target

    pairs = (
        ('{"task":"synthetic fixture one","inputs":{"x":"3 m"}}', '{"answer":{"y":"6 m"}}'),
        (
            '{"task":"synthetic fixture two","inputs":{"mass":"2 kg","speed":"4 m/s"}}',
            '{"answer":{"momentum":"8 kg·m/s","reference":"fixture-µ"}}',
        ),
        (
            '{"task":"synthetic fixture three","inputs":{"t":"0.25 s"}}',
            '{"steps":["double the input","report seconds"],"answer":{"t":"0.5 s"}}',
        ),
        (
            '{"task":"synthetic fixture four","inputs":{"force":"12 N","area":"3 m²"}}',
            '{"answer":{"pressure":"4 Pa"},"units":"SI","note":"synthetic"}',
        ),
        (
            '{"task":"synthetic fixture five","inputs":{"list":[1,2,3,5,8,13]}}',
            '{"steps":["sum the list","state the total"],"answer":{"total":32}}',
        ),
        (
            '{"task":"synthetic fixture six","refuse_if":"insufficient evidence"}',
            '{"refusal":"insufficient evidence","answer":null}',
        ),
    )
    return tuple(aligned_target(tokenizer, profile, prompt, target) for prompt, target in pairs)
