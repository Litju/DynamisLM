"""Accelerated LoRA serving: pinned PEFT-to-GGUF conversion, adapter-bound serving and gates.

This module extends the pinned base-only GGUF profile with converted Reason LoRA adapters.
It never changes ``PRIMARY_PROFILE``; adapter serving is a separately versioned identity
that binds the base GGUF, the pinned server binary, the pinned converter and every adapter
digest. Equivalence thresholds are module constants frozen before the first comparison.

Real-weight execution is not authorized by this module. Engineering qualification uses
the synthetic tiny fixture in ``adapter_fixture``.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dynamislm.serialization import canonical_hash
from projects.action.inference.a03_model_core import digest
from projects.reason import sft
from projects.reason.gguf_profile import (
    DECODE,
    GGUF_FILE,
    GGUF_REVISION,
    GGUF_SHA256,
    GGUF_SOURCE,
    LLAMA_BINARY_SHA256,
    LLAMA_REVISION,
    PRIMARY_PROFILE,
    SERVER_FLAGS,
    _request,
    _verify_file,
)
from projects.reason.local_profile import Profile, load_tokenizer, verify_artifacts

ADAPTER_PROFILE_VERSION = "reason-local-gguf-lora/1.0.0"
LORA_CONVERTER = "convert_lora_to_gguf.py"
LORA_CONVERTER_SHA256 = "9d278b02b1a7a848372f893015c078d150b5c0590859310c1a133440e772ff95"
BASE_CONVERTER = "convert_hf_to_gguf.py"
BASE_CONVERTER_SHA256 = "e816a9d7a0d10433009a2fa594e95e8d942f5ba5a40a57d3747708bd43884133"
# FP32 adapters are trained in FP32; the GGUF LoRA keeps them in F32 (no requantization).
LORA_OUTTYPE = "f32"
# Every adapter loads at global scale 0 (``--lora-scaled PATH:0``), so a request that omits
# the ``lora`` field is served by the base alone. Each request also names every adapter's
# scale, so it can never inherit another request's adapter state. The pinned
# ``--lora-init-without-apply`` is deliberately not used: it leaves the server's default
# per-request scale at 1.0, so a request without a ``lora`` field would apply every adapter.
ADAPTER_LOAD_FLAG = "--lora-scaled"
ADAPTER_LOAD_SCALE = "0"
REQUEST_POLICY = (
    "explicit per-request scale for every loaded adapter; at most one adapter at 1.0, "
    "all others 0.0; llama.cpp scale = request scale * alpha / rank, equal to PEFT"
)
# log(FLT_MIN): below this the server's float32 softmax probability is subnormal or zero
# (zero is reported as -FLT_MAX), so the returned log-probability is no longer exact.
FLOAT32_LOGPROB_FLOOR = math.log(1.1754943508222875e-38)
# A terminal EOS is forced by this logit bias (the pinned grammar cannot force EOG tokens).
TERMINAL_LOGIT_BIAS = 1e6
# Diagnostic only: request the whole vocabulary (the server caps at its size).
FULL_VOCABULARY_PROBS = 1 << 20
MIN_FULL_VOCABULARY = 100_000
FULL_VOCABULARY_RESPONSE_BYTES = 128_000_000
_ADAPTER_INPUTS = frozenset({"adapter_config.json", "adapter_model.safetensors", "metadata.json"})
_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
_TENSOR = re.compile(
    r"^base_model\.model\.model\.layers\.(\d+)\.self_attn\.([a-z_]+)\.lora_([AB])\.weight$"
)


@dataclass(frozen=True)
class LoraContract:
    rank: int
    alpha: int
    dropout: float
    target_modules: tuple[str, ...]


def _reason_lora() -> LoraContract:
    # Derived mechanically from the Reason SFT specification rather than restated.
    spec = sft._spec(sft.DEFAULT_CONFIG)["adaptation"]["lora"]
    return LoraContract(
        spec["rank"], spec["alpha"], spec["dropout"], tuple(sorted(spec["target_modules"]))
    )


REASON_LORA = _reason_lora()


@dataclass(frozen=True)
class EquivalenceThresholds:
    """Native FP32 + PEFT versus GGUF + GGUF LoRA, teacher-forced on fixed sequences.

    ``decisive_margin`` is the native top-1 minus top-2 log-probability gap above which the
    GGUF argmax must agree with the native argmax at every position.
    """

    max_abs_logprob: float
    p99_abs_logprob: float
    mean_abs_logprob: float
    decisive_margin: float
    min_argmax_agreement: float

    def __post_init__(self) -> None:
        values = (
            self.max_abs_logprob,
            self.p99_abs_logprob,
            self.mean_abs_logprob,
            self.decisive_margin,
        )
        if (
            any(not math.isfinite(value) or value <= 0 for value in values)
            or not self.mean_abs_logprob <= self.p99_abs_logprob <= self.max_abs_logprob
            or self.decisive_margin < 2 * self.max_abs_logprob
            or not 0 < self.min_argmax_agreement <= 1
        ):
            raise ValueError("invalid equivalence thresholds")


# Frozen before the first native-versus-GGUF comparison (see the README RES-947 section).
# F32 base: checks conversion and LoRA application; residual error is the pinned f16 KV
# cache and kernel accumulation order only.
F32_SERVING_THRESHOLDS = EquivalenceThresholds(
    max_abs_logprob=0.02,
    p99_abs_logprob=0.01,
    mean_abs_logprob=0.005,
    decisive_margin=0.05,
    min_argmax_agreement=0.95,
)
# Q8_0 base (the serving runtime for real weights): adds 8-bit block quantization error.
Q8_0_SERVING_THRESHOLDS = EquivalenceThresholds(
    max_abs_logprob=0.5,
    p99_abs_logprob=0.25,
    mean_abs_logprob=0.05,
    decisive_margin=1.0,
    min_argmax_agreement=0.95,
)


@dataclass(frozen=True)
class ConvertedAdapter:
    name: str
    peft_config_sha256: str
    peft_weights_sha256: str
    gguf_sha256: str

    def __post_init__(self) -> None:
        if not _NAME.match(self.name) or any(
            not re.fullmatch(r"[0-9a-f]{64}", value)
            for value in (self.peft_config_sha256, self.peft_weights_sha256, self.gguf_sha256)
        ):
            raise ValueError("invalid converted adapter record")


@dataclass(frozen=True)
class AdapterServingProfile:
    native: Profile
    base_gguf: tuple[str, str, str, str]
    adapters: tuple[ConvertedAdapter, ...]
    version: str = ADAPTER_PROFILE_VERSION

    def __post_init__(self) -> None:
        names = [adapter.name for adapter in self.adapters]
        digests = [adapter.gguf_sha256 for adapter in self.adapters]
        if (
            self.version != ADAPTER_PROFILE_VERSION
            or not self.adapters
            or len(set(names)) != len(names)
            or len(set(digests)) != len(digests)
            or len(self.base_gguf) != 4
            or not re.fullmatch(r"[0-9a-f]{64}", self.base_gguf[3])
        ):
            raise ValueError("invalid adapter serving profile")

    @property
    def identity(self) -> str:
        return canonical_hash(
            {
                "version": self.version,
                "native_profile": self.native.identity,
                "base_gguf": self.base_gguf,
                "llama_server": (LLAMA_REVISION, LLAMA_BINARY_SHA256),
                "lora_converter": (LLAMA_REVISION, LORA_CONVERTER, LORA_CONVERTER_SHA256),
                "lora_outtype": LORA_OUTTYPE,
                "lora_contract": REASON_LORA,
                "server_flags": SERVER_FLAGS,
                "adapter_load": (ADAPTER_LOAD_FLAG, f"<adapter>:{ADAPTER_LOAD_SCALE}"),
                "request_policy": REQUEST_POLICY,
                "transport": "owner-only Unix socket, raw tokenizer IDs, no chat rendering",
                "decode": DECODE,
                "adapters": self.adapters,
            }
        )


def primary_adapter_profile(adapters: Sequence[ConvertedAdapter]) -> AdapterServingProfile:
    """The real-weight adapter profile: pinned Q8_0 base plus the given converted adapters."""
    return AdapterServingProfile(
        PRIMARY_PROFILE.native,
        (GGUF_SOURCE, GGUF_REVISION, GGUF_FILE, GGUF_SHA256),
        tuple(adapters),
    )


# --- pinned llama.cpp source and conversion -------------------------------------------


def verify_llama_source(source: Path) -> None:
    """Require the exact pinned clean llama.cpp checkout and converter bytes."""
    if source.is_symlink() or not source.is_dir():
        raise ValueError("pinned llama.cpp source must be a regular directory")
    git = shutil.which("git")
    if git is None:
        raise ValueError("git is required to verify the pinned llama.cpp source")
    head = subprocess.run(
        [git, "-C", str(source), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    status = subprocess.run(
        [git, "-C", str(source), "status", "--porcelain", "--untracked-files=all"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if (
        head.returncode != 0
        or head.stdout.strip() != LLAMA_REVISION
        or status.returncode != 0
        or status.stdout.strip()
    ):
        raise ValueError("llama.cpp source differs from the pinned clean revision")
    for name, expected in (
        (LORA_CONVERTER, LORA_CONVERTER_SHA256),
        (BASE_CONVERTER, BASE_CONVERTER_SHA256),
    ):
        path = source / name
        if path.is_symlink() or not path.is_file() or digest(path) != expected:
            raise ValueError(f"pinned converter drift: {name}")


def _converter_environment(source: Path) -> dict[str, str]:
    return {
        "PATH": os.defpath,
        "LANG": "C",
        "PYTHONPATH": str((source / "gguf-py").resolve()),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONHASHSEED": "0",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "NO_LOCAL_GGUF": "",
    }


def _safetensors_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("adapter weights are not a safetensors file")
        (length,) = struct.unpack("<Q", prefix)
        if not 2 <= length <= 100_000_000:
            raise ValueError("adapter weights are not a safetensors file")
        raw = stream.read(length)
    if len(raw) != length:
        raise ValueError("adapter weights are truncated")
    header = _strict_json(raw)
    if not isinstance(header, dict):
        raise ValueError("adapter weights are not a safetensors file")
    header.pop("__metadata__", None)
    return header


# Every key PEFT 0.16.0 serializes for a LoraConfig (pinned runtime, ``peft==0.16.0``).
_PEFT_LORA_KEYS = (
    "alpha_pattern",
    "auto_mapping",
    "base_model_name_or_path",
    "bias",
    "corda_config",
    "eva_config",
    "exclude_modules",
    "fan_in_fan_out",
    "inference_mode",
    "init_lora_weights",
    "layer_replication",
    "layers_pattern",
    "layers_to_transform",
    "loftq_config",
    "lora_alpha",
    "lora_bias",
    "lora_dropout",
    "megatron_config",
    "megatron_core",
    "modules_to_save",
    "peft_type",
    "qalora_group_size",
    "r",
    "rank_pattern",
    "revision",
    "target_modules",
    "task_type",
    "trainable_token_indices",
    "use_dora",
    "use_qalora",
    "use_rslora",
)


def _required_values(contract: LoraContract) -> dict[str, Any]:
    # ``target_modules`` and ``base_model_name_or_path`` are checked separately.
    return {
        "alpha_pattern": {},
        "auto_mapping": None,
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
        "lora_alpha": contract.alpha,
        "lora_bias": False,
        "lora_dropout": contract.dropout,
        "megatron_config": None,
        "megatron_core": "megatron.core",
        "modules_to_save": None,
        "peft_type": "LORA",
        "qalora_group_size": 16,
        "r": contract.rank,
        "rank_pattern": {},
        "revision": None,
        "task_type": "CAUSAL_LM",
        "trainable_token_indices": None,
        "use_dora": False,
        "use_qalora": False,
        "use_rslora": False,
    }


def _exactly(observed: Any, required: Any) -> bool:
    """Equality that also requires the same JSON type (``True`` is not ``1``)."""
    return type(observed) is type(required) and observed == required


def _strict_json(raw: str | bytes) -> Any:
    """Parse JSON, rejecting duplicate object keys instead of keeping the last one."""

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        keys = [key for key, _ in items]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate JSON object key")
        return dict(items)

    return json.loads(raw, object_pairs_hook=pairs)


def validate_adapter(
    adapter_config: Mapping[str, Any],
    tensors: Mapping[str, Any],
    base_config: Mapping[str, Any],
    contract: LoraContract = REASON_LORA,
) -> None:
    """Fail closed unless a PEFT adapter is exactly the Reason SFT LoRA for this base.

    The configuration is checked against an exact allow-list: every key PEFT 0.16.0 writes
    for a LoRA, each with its single admissible value. Any other key, including keys added
    by later PEFT versions, is rejected.
    """
    targets = adapter_config.get("target_modules")
    name = adapter_config.get("base_model_name_or_path")
    if (
        set(adapter_config) != set(_PEFT_LORA_KEYS)
        or any(
            not _exactly(adapter_config[key], value)
            for key, value in _required_values(contract).items()
        )
        or not isinstance(targets, list)
        or any(type(target) is not str for target in targets)
        or len(set(targets)) != len(targets)
        or tuple(sorted(targets)) != contract.target_modules
        or type(name) is not str
        or not name
    ):
        raise ValueError("adapter configuration differs from the Reason SFT LoRA contract")
    layers = base_config.get("num_hidden_layers")
    hidden = base_config.get("hidden_size")
    head_dim = base_config.get("head_dim")
    heads = base_config.get("num_attention_heads")
    kv_heads = base_config.get("num_key_value_heads")
    if any(type(value) is not int or value <= 0 for value in (layers, hidden, head_dim, heads)):
        raise ValueError("base configuration lacks the attention geometry")
    assert isinstance(layers, int) and isinstance(hidden, int)
    assert isinstance(head_dim, int) and isinstance(heads, int) and isinstance(kv_heads, int)
    outputs = {
        "q_proj": heads * head_dim,
        "k_proj": kv_heads * head_dim,
        "v_proj": kv_heads * head_dim,
    }
    expected: dict[str, list[int]] = {}
    for layer in range(layers):
        for module in contract.target_modules:
            prefix = f"base_model.model.model.layers.{layer}.self_attn.{module}"
            expected[f"{prefix}.lora_A.weight"] = [contract.rank, hidden]
            expected[f"{prefix}.lora_B.weight"] = [outputs[module], contract.rank]
    if set(tensors) != set(expected):
        raise ValueError("adapter tensors differ from the Reason LoRA target inventory")
    for name, info in tensors.items():
        if (
            not _TENSOR.match(name)
            or not isinstance(info, Mapping)
            or info.get("dtype") != "F32"
            or info.get("shape") != expected[name]
        ):
            raise ValueError("adapter tensor dtype or geometry differs from the FP32 LoRA")


@dataclass(frozen=True)
class ConversionReceipt:
    adapter: ConvertedAdapter
    base_config_sha256: str
    native_initialization: str
    converter: tuple[str, str, str]
    outtype: str
    interpreter: str
    seconds: float
    gguf_metadata: dict[str, Any] = field(compare=False)


def convert_adapter(
    adapter_directory: Path,
    native_directory: Path,
    native: Profile,
    llama_source: Path,
    interpreter: Path,
    output: Path,
    *,
    name: str,
) -> ConversionReceipt:
    """Convert one PEFT LoRA with the pinned converter against the verified base config."""
    started = time.monotonic()
    verify_llama_source(llama_source)
    verify_artifacts(native_directory, native.candidate)
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("converted adapter output must be a new file in an existing directory")
    if (
        adapter_directory.is_symlink()
        or not adapter_directory.is_dir()
        or {path.name for path in adapter_directory.iterdir()} != _ADAPTER_INPUTS
        or any((adapter_directory / item).is_symlink() for item in _ADAPTER_INPUTS)
    ):
        raise ValueError("adapter directory must hold exactly the checkpoint authority files")
    with tempfile.TemporaryDirectory(prefix="reason-lora-") as temp:
        stage = Path(temp)
        lora_stage = stage / "lora"
        base_stage = stage / "base"
        lora_stage.mkdir()
        base_stage.mkdir()
        for item in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copyfile(adapter_directory / item, lora_stage / item)
        # The converter needs only the base configuration; no base weights are staged.
        shutil.copyfile(native_directory / "config.json", base_stage / "config.json")
        config_digest = digest(lora_stage / "adapter_config.json")
        weights_digest = digest(lora_stage / "adapter_model.safetensors")
        base_config_digest = digest(base_stage / "config.json")
        if base_config_digest != dict(native.candidate.artifacts)["config.json"]:
            raise ValueError("staged base configuration differs from the pinned snapshot")
        adapter_config = _strict_json((lora_stage / "adapter_config.json").read_text())
        base_config = _strict_json((base_stage / "config.json").read_text())
        validate_adapter(
            adapter_config,
            _safetensors_header(lora_stage / "adapter_model.safetensors"),
            base_config,
        )
        metadata = _strict_json((adapter_directory / "metadata.json").read_text())
        initialization = canonical_hash(native.candidate)
        if (
            not isinstance(metadata, dict)
            or not isinstance(metadata.get("identity"), dict)
            or metadata["identity"].get("native_initialization") != initialization
            or metadata.get("adapter_sha256") != weights_digest
        ):
            raise ValueError("adapter was not trained from this pinned base or its bytes drifted")
        target = stage / "adapter.gguf"
        completed = subprocess.run(
            [
                str(interpreter),
                "-B",
                str((llama_source / LORA_CONVERTER).resolve()),
                "--outtype",
                LORA_OUTTYPE,
                "--outfile",
                str(target),
                "--base",
                str(base_stage),
                str(lora_stage),
            ],
            cwd=stage,
            env=_converter_environment(llama_source),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=1800,
            check=False,
        )
        if completed.returncode != 0 or target.is_symlink() or not target.is_file():
            raise RuntimeError(
                "pinned LoRA converter failed: " + completed.stderr.decode(errors="replace")[-2000:]
            )
        if (
            digest(lora_stage / "adapter_config.json") != config_digest
            or digest(lora_stage / "adapter_model.safetensors") != weights_digest
        ):
            raise ValueError("converter input changed during conversion")
        gguf_metadata = verify_lora_gguf(target, base_config)
        shutil.copyfile(target, output)
    verify_llama_source(llama_source)
    record = ConvertedAdapter(name, config_digest, weights_digest, digest(output))
    return ConversionReceipt(
        record,
        base_config_digest,
        initialization,
        (LLAMA_REVISION, LORA_CONVERTER, LORA_CONVERTER_SHA256),
        LORA_OUTTYPE,
        str(interpreter),
        time.monotonic() - started,
        gguf_metadata,
    )


# --- minimal GGUF reader (metadata and tensor inventory only) -------------------------

_GGUF_SCALARS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
GGML_TYPE_F32 = 0


def read_gguf_inventory(
    path: Path,
) -> tuple[dict[str, Any], dict[str, tuple[int, tuple[int, ...]]]]:
    """Return GGUF key-values and tensor ``name -> (ggml type, shape)`` without tensor data."""
    with path.open("rb") as stream:

        def take(size: int) -> bytes:
            raw = stream.read(size)
            if len(raw) != size:
                raise ValueError("truncated GGUF header")
            return raw

        def scalar(code: str) -> Any:
            return struct.unpack(code, take(struct.calcsize(code)))[0]

        def string() -> str:
            length = scalar("<Q")
            if length > 1 << 20:
                raise ValueError("GGUF string exceeds the reader bound")
            return take(length).decode()

        def value(kind: int) -> Any:
            if kind in _GGUF_SCALARS:
                return scalar(_GGUF_SCALARS[kind])
            if kind == 8:
                return string()
            if kind == 9:
                inner = scalar("<I")
                count = scalar("<Q")
                if count > 1 << 24:
                    raise ValueError("GGUF array exceeds the reader bound")
                return [value(inner) for _ in range(count)]
            raise ValueError("unknown GGUF value type")

        if take(4) != b"GGUF" or scalar("<I") != 3:
            raise ValueError("not a GGUF version 3 file")
        tensor_count = scalar("<Q")
        kv_count = scalar("<Q")
        if tensor_count > 1 << 20 or kv_count > 1 << 16:
            raise ValueError("GGUF header exceeds the reader bound")
        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key = string()
            if key in metadata:
                raise ValueError("duplicate GGUF key")
            metadata[key] = value(scalar("<I"))
        tensors: dict[str, tuple[int, tuple[int, ...]]] = {}
        for _ in range(tensor_count):
            name = string()
            dims = scalar("<I")
            if not 0 < dims <= 4:
                raise ValueError("invalid GGUF tensor rank")
            shape = tuple(scalar("<Q") for _ in range(dims))
            kind = scalar("<I")
            scalar("<Q")
            if name in tensors:
                raise ValueError("duplicate GGUF tensor")
            tensors[name] = (kind, shape)
    return metadata, tensors


def verify_lora_gguf(
    path: Path, base_config: Mapping[str, Any], contract: LoraContract = REASON_LORA
) -> dict[str, Any]:
    """Check a converted adapter is an F32 LoRA for exactly the contract's targets."""
    metadata, tensors = read_gguf_inventory(path)
    layers = base_config["num_hidden_layers"]
    hidden = base_config["hidden_size"]
    heads = base_config["num_attention_heads"]
    kv_heads = base_config["num_key_value_heads"]
    head_dim = base_config["head_dim"]
    gguf_names = {"q_proj": ("attn_q", heads * head_dim), "v_proj": ("attn_v", kv_heads * head_dim)}
    if set(contract.target_modules) - set(gguf_names):
        raise ValueError("no GGUF tensor mapping for a Reason LoRA target")
    expected: dict[str, tuple[int, tuple[int, ...]]] = {}
    for layer in range(layers):
        for module in contract.target_modules:
            short, width = gguf_names[module]
            # GGUF shapes are innermost-first: A is [hidden, rank], B is [rank, out].
            expected[f"blk.{layer}.{short}.weight.lora_a"] = (
                GGML_TYPE_F32,
                (hidden, contract.rank),
            )
            expected[f"blk.{layer}.{short}.weight.lora_b"] = (GGML_TYPE_F32, (contract.rank, width))
    if (
        metadata.get("general.type") != "adapter"
        or metadata.get("adapter.type") != "lora"
        or metadata.get("adapter.lora.alpha") != float(contract.alpha)
        or metadata.get("general.architecture") != "qwen3"
        or "adapter.alora.invocation_tokens" in metadata
        or tensors != expected
    ):
        raise ValueError("converted GGUF is not the expected F32 Reason LoRA")
    return {
        "general.type": metadata["general.type"],
        "adapter.type": metadata["adapter.type"],
        "adapter.lora.alpha": metadata["adapter.lora.alpha"],
        "tensors": len(tensors),
    }


# --- adapter-bound serving --------------------------------------------------------------


@dataclass(frozen=True)
class TokenScores:
    """Teacher-forced scores for one fixed target sequence."""

    target: tuple[int, ...]
    logprobs: tuple[float, ...]
    argmax: tuple[int, ...]
    margins: tuple[float, ...] = ()


def lora_request(adapters: Sequence[str], active: str | None) -> list[dict[str, float | int]]:
    """Explicit scale for every loaded adapter: the active one at 1.0, all others at 0.0."""
    if active is not None and active not in adapters:
        raise ValueError("requested adapter is not loaded by this profile")
    return [
        {"id": index, "scale": 1.0 if name == active else 0.0}
        for index, name in enumerate(adapters)
    ]


def _check_lora_echo(result: Mapping[str, Any], expected: list[dict[str, float | int]]) -> None:
    settings = result.get("generation_settings")
    echoed = settings.get("lora") if isinstance(settings, dict) else None
    if echoed != expected:
        # The echo shows what the server parsed from the request (an unknown id would also
        # echo back); the loaded inventory is checked separately at start-up.
        raise ValueError("server did not parse exactly the requested adapter scales")


def token_grammar(target: Sequence[int]) -> str:
    """A GBNF grammar that admits exactly this token-ID sequence."""
    if not target or any(type(token) is not int or token < 0 for token in target):
        raise ValueError("teacher forcing requires a non-empty token sequence")
    return "root ::= " + " ".join(f"<[{token}]>" for token in target)


def parse_forced_scores(result: Mapping[str, Any], target: Sequence[int]) -> TokenScores:
    """Read exact pre-sampling target log-probabilities; fail closed on any deviation."""
    probabilities = result.get("completion_probabilities")
    if not isinstance(probabilities, list) or len(probabilities) != len(target):
        raise ValueError("server did not score every forced target token")
    logprobs: list[float] = []
    argmax: list[int] = []
    for expected, entry in zip(target, probabilities, strict=True):
        if not isinstance(entry, dict) or entry.get("id") != expected:
            raise ValueError("server sampled a token outside the forced target")
        top = entry.get("top_logprobs")
        value = entry.get("logprob")
        if (
            not isinstance(top, list)
            or len(top) != 1
            or not isinstance(top[0], dict)
            or type(top[0].get("id")) is not int
            or type(value) is not float
            or not math.isfinite(value)
            or value > 0
            or value <= FLOAT32_LOGPROB_FLOOR
        ):
            raise ValueError("target log-probability is missing, non-finite or not exact")
        logprobs.append(value)
        argmax.append(top[0]["id"])
    return TokenScores(tuple(target), tuple(logprobs), tuple(argmax))


class SplitUtf8Error(ValueError):
    """A fixed sequence contains tokens the pinned server cannot score individually."""


def _byte_decoder() -> dict[str, int]:
    # The GPT-2 byte-level alphabet used by the Qwen3 BPE tokenizer.
    printable = [
        *range(ord("!"), ord("~") + 1),
        *range(ord("\u00a1"), ord("\u00ac") + 1),
        *range(ord("\u00ae"), ord("\u00ff") + 1),
    ]
    codes = list(printable)
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            codes.append(256 + extra)
            extra += 1
    return {chr(code): byte for byte, code in zip(printable, codes, strict=True)}


_BYTE_DECODER = _byte_decoder()


def token_bytes(tokenizer: Any, ids: Sequence[int]) -> list[bytes]:
    """Exact raw bytes of each byte-level BPE token (no UTF-8 repair)."""
    pieces = tokenizer.convert_ids_to_tokens(list(ids))
    if len(pieces) != len(ids) or any(type(piece) is not str or not piece for piece in pieces):
        raise ValueError("tokenizer did not map every token to a byte-level piece")
    out = []
    for piece in pieces:
        if any(character not in _BYTE_DECODER for character in piece):
            raise ValueError("token is not a byte-level BPE piece")
        out.append(bytes(_BYTE_DECODER[character] for character in piece))
    return out


def _utf8_complete_length(text: bytes) -> int:
    """Port of the pinned server's ``validate_utf8`` (tools/server/server-common.cpp)."""
    length = len(text)
    for back in range(1, min(4, length) + 1):
        byte = text[length - back]
        if (byte & 0xE0) == 0xC0 and back < 2:
            return length - back
        if (byte & 0xF0) == 0xE0 and back < 3:
            return length - back
        if (byte & 0xF8) == 0xF0 and back < 4:
            return length - back
    return length


def utf8_dropped_positions(pieces: Sequence[bytes]) -> list[int]:
    """Generated positions for which the pinned server emits no probability entry.

    The server appends a token's probabilities only when the generated text so far does
    not end in a cut-off multi-byte character, so such tokens are silently skipped.
    """
    text = b""
    dropped = []
    for index, piece in enumerate(pieces):
        text += piece
        if _utf8_complete_length(text) < len(text):
            dropped.append(index)
    return dropped


def screen_fixed_sequences(
    tokenizer: Any, sequences: Sequence[tuple[Sequence[int], Sequence[int]]], eos: Sequence[int]
) -> None:
    """Mechanical pre-screen of gate inputs: reject any sequence the server cannot score."""
    for number, (_, target) in enumerate(sequences):
        body = list(target[:-1]) if target and target[-1] in eos else list(target)
        dropped = utf8_dropped_positions(token_bytes(tokenizer, body))
        if dropped:
            raise SplitUtf8Error(f"fixed sequence {number} has split UTF-8 tokens at {dropped}")


def peak_rss_bytes(pid: int) -> int:
    """Peak resident set size (VmHWM) of a live process, from procfs."""
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            amount, unit = line.split()[1:3]
            if unit != "kB":
                raise ValueError("unexpected procfs memory unit")
            return int(amount) * 1024
    raise ValueError("procfs reports no peak resident set size")


@dataclass(frozen=True)
class AdapterGguf:
    profile: AdapterServingProfile
    tokenizer: Any
    socket_path: Path
    pid: int
    load_seconds: float
    attached: bool

    @property
    def adapter_names(self) -> tuple[str, ...]:
        return tuple(adapter.name for adapter in self.profile.adapters) if self.attached else ()

    def _payload(self, active: str | None) -> tuple[dict[str, Any], list[dict[str, float | int]]]:
        if not self.attached:
            if active is not None:
                raise ValueError("base-only control engine has no adapters")
            return {}, []
        scales = lora_request(self.adapter_names, active)
        return {"lora": scales}, scales

    def _post(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("adapter request requires a positive finite timeout")
        return _request(self.socket_path, "/completion", payload, timeout)

    def _budget(self, prompt: Sequence[int], cap: int) -> None:
        native = self.profile.native
        if (
            not 0 < len(prompt) <= native.prompt_limit
            or not 0 < cap <= native.generation_limit
            or len(prompt) + cap > native.context_limit
        ):
            raise ValueError("adapter request exceeds the frozen context or generation budget")

    def teacher_forced(
        self, prefix: Sequence[int], target: Sequence[int], adapter: str | None
    ) -> TokenScores:
        """Score a fixed target exactly from the pinned server's full-vocabulary softmax.

        Non-terminal target tokens are forced by a token-ID grammar. With ``n_probs > 0``
        the pinned server computes pre-sampling probabilities by a softmax over the full
        raw logit vector and reports the sampled (forced) token's own probability from that
        full vector, so it is never truncated by top-k. The pinned grammar sampler cannot
        force an end-of-generation token (it admits EOG only on an empty grammar stack), so
        a terminal EOS is scored by a second request on ``prefix + body`` that returns the
        full vocabulary and must contain the EOS.
        """
        if not target:
            raise ValueError("teacher forcing requires a non-empty target")
        self._budget(prefix, len(target))
        eos = self.profile.native.candidate.eos
        body = list(target[:-1]) if target[-1] in eos else list(target)
        if any(token in eos for token in body):
            raise ValueError("end-of-sequence tokens may only terminate a forced target")
        dropped = utf8_dropped_positions(token_bytes(self.tokenizer, body))
        if dropped:
            raise SplitUtf8Error(
                f"target tokens at {dropped} end inside a UTF-8 character; the pinned server "
                "reports no probability for them"
            )
        extra, scales = self._payload(adapter)
        timeout = self.profile.native.timeout_seconds
        logprobs: list[float] = []
        argmax: list[int] = []
        if body:
            result = self._post(
                {
                    **DECODE,
                    **extra,
                    "prompt": list(prefix),
                    "n_predict": len(body),
                    "grammar": token_grammar(body),
                    "n_probs": 1,
                    "post_sampling_probs": False,
                    "ignore_eos": False,
                },
                timeout,
            )
            if self.attached:
                _check_lora_echo(result, scales)
            if result.get("truncated") is not False or result.get("tokens_evaluated") != len(
                prefix
            ):
                raise ValueError("teacher-forced request did not preserve the prefix")
            forced = parse_forced_scores(result, body)
            logprobs += forced.logprobs
            argmax += forced.argmax
        if len(body) < len(target):
            # The terminal EOS is forced with a logit bias instead of the grammar. The bias
            # acts on the sampler's copy of the logits; the reported probability comes from
            # the same raw-logit softmax and summation path as the grammar-forced tokens.
            result = self._post(
                {
                    **DECODE,
                    **extra,
                    "prompt": [*prefix, *body],
                    "n_predict": 1,
                    "n_probs": 1,
                    "logit_bias": [[target[-1], TERMINAL_LOGIT_BIAS]],
                    "post_sampling_probs": False,
                    "ignore_eos": False,
                },
                timeout,
            )
            if self.attached:
                _check_lora_echo(result, scales)
            if result.get("truncated") is not False or result.get("tokens_evaluated") != len(
                prefix
            ) + len(body):
                raise ValueError("terminal scoring request did not preserve the prefix")
            terminal = parse_forced_scores(result, target[-1:])
            logprobs += terminal.logprobs
            argmax += terminal.argmax
        return TokenScores(tuple(target), tuple(logprobs), tuple(argmax))

    def complete(
        self,
        prompt: Sequence[int],
        cap: int,
        adapter: str | None,
        *,
        length_probe: bool = False,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Greedy completion with explicit adapter scales; same stop contract as C05."""
        self._budget(prompt, cap)
        extra, scales = self._payload(adapter)
        timeout = (
            self.profile.native.timeout_seconds if timeout_seconds is None else timeout_seconds
        )
        started = time.monotonic()
        result = self._post(
            {
                **DECODE,
                **extra,
                "prompt": list(prompt),
                "n_predict": cap,
                "ignore_eos": length_probe,
            },
            timeout,
        )
        wall = time.monotonic() - started
        if self.attached:
            _check_lora_echo(result, scales)
        tokens = result.get("tokens")
        stop = result.get("stop_type")
        predicted = result.get("tokens_predicted")
        if (
            result.get("truncated") is not False
            or result.get("tokens_evaluated") != len(prompt)
            or stop not in ("eos", "limit")
            or not isinstance(tokens, list)
            or any(type(token) is not int for token in tokens)
            or type(predicted) is not int
            or not 0 < predicted <= cap
            or (len(tokens) != predicted and not (stop == "eos" and len(tokens) == predicted - 1))
            or (stop == "limit" and predicted != cap)
            or (length_probe and stop != "limit")
        ):
            raise ValueError("adapter response does not preserve the prompt and stopping contract")
        timings = result["timings"]
        return {
            "token_ids": tokens,
            "new_tokens": predicted,
            "finish_reason": "eos" if stop == "eos" else "length",
            "wall_seconds": wall,
            "prompt_seconds": timings["prompt_ms"] / 1000,
            "decode_seconds": timings["predicted_ms"] / 1000,
            "decode_tokens_per_second": timings["predicted_per_second"],
        }

    def normalizer_diagnostic(
        self, prompt: Sequence[int], adapter: str | None, token: int
    ) -> dict[str, Any]:
        """Measure the server's float32 softmax normalization at one position (not a gate).

        Reports ``log(sum p)`` over the full-vocabulary response; the ``n_probs: 1`` path
        (used by scoring) minus the full-vocabulary path for the top token; and the
        logit-bias terminal path minus the full-vocabulary path for ``token``. Equal
        differences show the biased request reports the unbiased full-softmax probability,
        up to the float32 summation-order bias shared with forced tokens.
        """
        self._budget(prompt, 1)
        extra, _ = self._payload(adapter)
        full = _call(
            self.socket_path,
            "/completion",
            {
                **DECODE,
                **extra,
                "prompt": list(prompt),
                "n_predict": 1,
                "n_probs": FULL_VOCABULARY_PROBS,
                "post_sampling_probs": False,
            },
            self.profile.native.timeout_seconds,
            FULL_VOCABULARY_RESPONSE_BYTES,
        )
        entries = full["completion_probabilities"][0]["top_logprobs"]
        if len(entries) < MIN_FULL_VOCABULARY:
            raise ValueError("server did not return the full vocabulary distribution")
        values = {item["id"]: item["logprob"] for item in entries}
        if len(values) != len(entries) or token not in values:
            raise ValueError("full vocabulary response is malformed")
        total = math.fsum(math.exp(value) for value in values.values())
        leader = entries[0]
        single = self._post(
            {
                **DECODE,
                **extra,
                "prompt": list(prompt),
                "n_predict": 1,
                "n_probs": 1,
                "post_sampling_probs": False,
            },
            self.profile.native.timeout_seconds,
        )["completion_probabilities"][0]
        if single["id"] != leader["id"]:
            raise ValueError("normalizer diagnostic paths disagree on the argmax")
        biased = self.teacher_forced(prompt, [token], adapter).logprobs[0]
        return {
            "vocabulary": len(entries),
            "full_path_log_sum_p": math.log(total),
            "single_minus_full_logprob_top_token": single["logprob"] - leader["logprob"],
            "terminal_bias_minus_full_logprob": biased - values[token],
        }

    def peak_rss_bytes(self) -> int:
        return peak_rss_bytes(self.pid)


def _verify_adapter_files(
    profile: AdapterServingProfile, adapter_files: Sequence[Path]
) -> list[Path]:
    if len(adapter_files) != len(profile.adapters):
        raise ValueError("adapter files must align with the profile adapters")
    resolved = []
    for record, path in zip(profile.adapters, adapter_files, strict=True):
        _verify_file(path, record.gguf_sha256)
        text = str(path.resolve())
        if any(character in text for character in (",", ":", "\n")):
            raise ValueError("adapter path cannot be passed unambiguously to the pinned server")
        resolved.append(path.resolve())
    return resolved


@contextmanager
def open_adapter_gguf(
    native_directory: Path,
    base_weights: Path,
    adapter_files: Sequence[Path],
    binary: Path,
    profile: AdapterServingProfile,
    *,
    attach: bool = True,
    ready_seconds: float = 90,
    tokenizer_device: str = "cpu",
) -> Iterator[AdapterGguf]:
    """Start one private offline server with the base GGUF and the profile's adapters.

    ``attach=False`` starts a base-only control on the same pinned base and flags, used to
    prove that zero-scale adapters leave the base computation unchanged.
    """
    started = time.monotonic()
    _verify_file(base_weights, profile.base_gguf[3])
    _verify_file(binary, LLAMA_BINARY_SHA256)
    lora_files = _verify_adapter_files(profile, adapter_files)
    tokenizer = load_tokenizer(
        native_directory,
        profile.native,
        **({"device": tokenizer_device} if tokenizer_device != "cpu" else {}),
    )
    native = profile.native
    lora_args: list[str] = []
    if attach:
        for path in lora_files:
            lora_args += [ADAPTER_LOAD_FLAG, f"{path}:{ADAPTER_LOAD_SCALE}"]
    with tempfile.TemporaryDirectory(prefix="reason-lora-cpu-") as temp:
        work = Path(temp)
        socket_path = work / "engine.sock"
        env = {
            "PATH": os.defpath,
            "LANG": "C",
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "LLAMA_ARG_OFFLINE": "1",
        }
        with (work / "server.log").open("wb") as log:
            process = subprocess.Popen(
                [
                    str(binary.resolve()),
                    "-m",
                    str(base_weights.resolve()),
                    "--host",
                    str(socket_path),
                    "--ctx-size",
                    str(native.context_limit),
                    "--threads",
                    str(native.threads),
                    "--threads-batch",
                    str(native.threads),
                    *SERVER_FLAGS,
                    *lora_args,
                ],
                cwd=work,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
            )
            try:
                deadline = time.monotonic() + ready_seconds
                while process.poll() is None and time.monotonic() < deadline:
                    if socket_path.exists():
                        try:
                            ready = _request(socket_path, "/health", None, 1)
                        except (OSError, RuntimeError):
                            ready = {}
                        if ready.get("status") == "ok":
                            break
                    time.sleep(0.05)
                else:
                    raise RuntimeError("adapter GGUF engine did not become ready offline")
                if attach:
                    _check_loaded_adapters(socket_path, lora_files)
                yield AdapterGguf(
                    profile,
                    tokenizer,
                    socket_path,
                    process.pid,
                    time.monotonic() - started,
                    attach,
                )
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


def _check_loaded_adapters(socket_path: Path, lora_files: Sequence[Path]) -> None:
    connection_result = _request_list(socket_path, "/lora-adapters")
    expected = [
        {"id": index, "path": str(path), "scale": 0.0} for index, path in enumerate(lora_files)
    ]
    observed = [
        {"id": item.get("id"), "path": item.get("path"), "scale": item.get("scale")}
        for item in connection_result
        if isinstance(item, dict)
    ]
    if observed != expected or len(observed) != len(connection_result):
        raise ValueError("server adapter inventory differs from the profile")


def _call(
    socket_path: Path,
    path: str,
    payload: dict[str, Any],
    timeout: float,
    limit: int,
) -> dict[str, Any]:
    """POST like ``gguf_profile._request`` but with an explicit response byte bound."""
    from projects.reason.gguf_profile import _UnixConnection

    connection = _UnixConnection(socket_path, timeout)
    try:
        connection.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"local engine rejected {path} with status {response.status}")
        raw = response.read(limit + 1)
        if len(raw) > limit:
            raise ValueError("local engine response exceeds the byte bound")
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise ValueError("local engine returned an invalid response")
        return result
    finally:
        connection.close()


def _request_list(socket_path: Path, path: str) -> list[Any]:
    from projects.reason.gguf_profile import _UnixConnection

    connection = _UnixConnection(socket_path, 5)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"local engine rejected {path} with status {response.status}")
        raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError("local engine response exceeds the profile byte limit")
        result = json.loads(raw)
        if not isinstance(result, list):
            raise ValueError("local engine returned an invalid adapter inventory")
        return result
    finally:
        connection.close()


# --- native reference -------------------------------------------------------------------


def native_teacher_forced(
    model: Any, prefix: Sequence[int], target: Sequence[int], *, device: str | None = None
) -> TokenScores:
    """Native FP32 (+PEFT) target log-probabilities, argmax and top-1/top-2 margins."""
    import torch  # type: ignore[import-not-found]

    if not prefix or not target:
        raise ValueError("teacher forcing requires a prefix and a target")
    device_obj: Any = model.device if device is None else torch.device(device)
    if model.device.type != device_obj.type:
        raise ValueError("native scoring device differs from model device")
    cuda = device_obj.type == "cuda"
    ids = torch.tensor([list(prefix) + list(target[:-1])], dtype=torch.long, device=device_obj)
    with torch.inference_mode():
        kwargs = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "use_cache": False}
        if cuda:
            kwargs["logits_to_keep"] = len(target)
        logits = model(**kwargs).logits
    allowed_cuda_dtype = cuda and logits.dtype in (torch.float16, torch.bfloat16)
    if logits.dtype != torch.float32 and not allowed_cuda_dtype:
        raise ValueError("native reference must produce FP32 logits")
    selected = logits[0, len(prefix) - 1 if not cuda else -len(target) :]
    window = (selected.float() if cuda else selected.double()).log_softmax(-1)
    if window.shape[0] != len(target) or not bool(torch.isfinite(window).all()):
        raise ValueError("native reference produced non-finite or misaligned scores")
    top = window.topk(2, dim=-1)
    chosen = window.gather(1, torch.tensor(list(target), device=device_obj).unsqueeze(1)).squeeze(1)
    return TokenScores(
        tuple(int(token) for token in target),
        tuple(float(value) for value in chosen.tolist()),
        tuple(int(value) for value in top.indices[:, 0].tolist()),
        tuple(float(value) for value in (top.values[:, 0] - top.values[:, 1]).tolist()),
    )


# --- gates ------------------------------------------------------------------------------


@dataclass(frozen=True)
class EquivalenceReport:
    tokens: int
    max_abs_logprob: float
    p99_abs_logprob: float
    mean_abs_logprob: float
    argmax_agreement: float
    decisive_positions: int
    decisive_disagreements: int
    passed: bool


def _quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    # Nearest-rank (upper) quantile: conservative, deterministic, no interpolation.
    return ordered[min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)]


def compare_scores(
    native: Sequence[TokenScores],
    served: Sequence[TokenScores],
    thresholds: EquivalenceThresholds,
) -> EquivalenceReport:
    """Apply the frozen equivalence thresholds to aligned teacher-forced scores."""
    if not native or len(native) != len(served):
        raise ValueError("equivalence requires aligned non-empty sequence sets")
    deltas: list[float] = []
    agree = 0
    decisive = 0
    decisive_wrong = 0
    for reference, candidate in zip(native, served, strict=True):
        if (
            reference.target != candidate.target
            or len(reference.margins) != len(reference.target)
            or len(candidate.logprobs) != len(candidate.target)
        ):
            raise ValueError("native and served scores are not aligned")
        for index, (left, right) in enumerate(
            zip(reference.logprobs, candidate.logprobs, strict=True)
        ):
            if not (math.isfinite(left) and math.isfinite(right)):
                raise ValueError("non-finite score in equivalence comparison")
            deltas.append(abs(left - right))
            same = reference.argmax[index] == candidate.argmax[index]
            agree += same
            if reference.margins[index] >= thresholds.decisive_margin:
                decisive += 1
                decisive_wrong += not same
    count = len(deltas)
    worst = max(deltas)
    p99 = _quantile(deltas, 0.99)
    mean = math.fsum(deltas) / count
    agreement = agree / count
    passed = (
        worst <= thresholds.max_abs_logprob
        and p99 <= thresholds.p99_abs_logprob
        and mean <= thresholds.mean_abs_logprob
        and agreement >= thresholds.min_argmax_agreement
        and decisive_wrong == 0
    )
    return EquivalenceReport(count, worst, p99, mean, agreement, decisive, decisive_wrong, passed)


def max_abs_difference(left: Sequence[TokenScores], right: Sequence[TokenScores]) -> float:
    if not left or len(left) != len(right):
        raise ValueError("difference requires aligned non-empty score sets")
    worst = 0.0
    for a, b in zip(left, right, strict=True):
        if a.target != b.target:
            raise ValueError("score sets are not aligned")
        for x, y in zip(a.logprobs, b.logprobs, strict=True):
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError("non-finite score")
            worst = max(worst, abs(x - y))
    return worst


def adapter_is_discriminating(
    native_base: Sequence[TokenScores],
    native_adapter: Sequence[TokenScores],
    thresholds: EquivalenceThresholds,
) -> bool:
    """The adapter must move native scores by more than twice the equivalence tolerance.

    Otherwise an unapplied adapter could still pass equivalence, so the gate has no power.
    """
    return max_abs_difference(native_base, native_adapter) > 2 * thresholds.max_abs_logprob


def scores_identical(left: Sequence[TokenScores], right: Sequence[TokenScores]) -> bool:
    """Bitwise equality of served scores (repeatability and zero-scale isolation)."""
    return len(left) == len(right) and all(
        a.target == b.target and a.logprobs == b.logprobs and a.argmax == b.argmax
        for a, b in zip(left, right, strict=True)
    )


@dataclass(frozen=True)
class DeadlineGate:
    """A capped response must finish inside the deadline at the measured adapter rate."""

    cap_tokens: int
    deadline_seconds: float
    prefill_allowance_seconds: float
    min_decode_tokens_per_second: float

    def __post_init__(self) -> None:
        if (
            type(self.cap_tokens) is not int
            or self.cap_tokens <= 0
            or not all(
                math.isfinite(value) and value > 0
                for value in (
                    self.deadline_seconds,
                    self.prefill_allowance_seconds,
                    self.min_decode_tokens_per_second,
                )
            )
            or self.cap_tokens / self.min_decode_tokens_per_second + self.prefill_allowance_seconds
            > self.deadline_seconds
        ):
            raise ValueError("deadline gate is internally inconsistent")

    def evaluate(
        self,
        decode_tokens_per_second: float,
        prompt_seconds: float,
        capped_wall_seconds: float,
    ) -> dict[str, Any]:
        """Measured adapter-applied rate, prefill and a real capped run versus the gate."""
        values = (decode_tokens_per_second, prompt_seconds, capped_wall_seconds)
        if not all(math.isfinite(value) and value >= 0 for value in values):
            raise ValueError("deadline measurements must be finite and non-negative")
        projected = (
            math.inf
            if decode_tokens_per_second == 0
            else self.cap_tokens / decode_tokens_per_second + self.prefill_allowance_seconds
        )
        checks = {
            "rate": decode_tokens_per_second >= self.min_decode_tokens_per_second,
            "prefill": prompt_seconds <= self.prefill_allowance_seconds,
            "projected_capped_seconds": projected <= self.deadline_seconds,
            "measured_capped_seconds": capped_wall_seconds <= self.deadline_seconds,
        }
        return {
            "gate": self,
            "decode_tokens_per_second": decode_tokens_per_second,
            "prompt_seconds": prompt_seconds,
            "projected_capped_seconds": projected,
            "measured_capped_seconds": capped_wall_seconds,
            "checks": checks,
            "passed": all(checks.values()),
        }


# The design record (RES-947 section 5): 600 s per response, 1,792-token cap, 25 s prefill
# allowance, and therefore at least 3.2 adapter-applied decode tokens/s.
REASON_DEADLINE_GATE = DeadlineGate(
    cap_tokens=PRIMARY_PROFILE.native.generation_limit,
    deadline_seconds=float(PRIMARY_PROFILE.native.timeout_seconds),
    prefill_allowance_seconds=25.0,
    min_decode_tokens_per_second=3.2,
)


def greedy_agreement(
    native_tokens: Sequence[int],
    served_tokens: Sequence[int],
    native_margins: Sequence[float],
    eos: Sequence[int],
    thresholds: EquivalenceThresholds,
) -> dict[str, Any]:
    """Free-running greedy agreement; a divergence passes only at a native near-tie.

    ``native_margins[i]`` is the native top-1 minus top-2 gap at generated position ``i``.
    Trailing EOS tokens are removed from both sides because the server omits the EOS it
    stops on while native generation includes it.
    """
    native = list(native_tokens)
    served = list(served_tokens)
    if len(native_margins) != len(native):
        raise ValueError("native margins must align with the native greedy tokens")
    if native and native[-1] in eos:
        native.pop()
    if served and served[-1] in eos:
        served.pop()
    matched = 0
    for left, right in zip(native, served, strict=False):
        if left != right:
            break
        matched += 1
    identical = native == served
    near_tie = (
        not identical
        and matched < len(native)
        and native_margins[matched] < thresholds.decisive_margin
    )
    return {
        "native_tokens": len(native),
        "served_tokens": len(served),
        "matched_prefix": matched,
        "identical": identical,
        "divergence_at_native_near_tie": near_tie,
        "passed": identical or near_tie,
    }
