"""Pinned local CPU model profiles and Reason chat/generation boundary."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from dataclasses import dataclass
from importlib import import_module, metadata
from pathlib import Path
from typing import Any, Literal

from dynamislm.serialization import canonical_hash
from projects.action.inference.a03_model_core import digest

type Family = Literal["smollm3", "qwen3"]
type Precision = Literal["fp32", "dynamic-int8"]
PROFILE_VERSION = "reason-local-cpu/1.0.0"
PYTHON = "3.13.13"
PYTHON_COMPILER = "Clang 22.1.3 "
TORCH_GIT = "5c4886908584029761b579af026dcfb627c84070"
TORCH_CONFIGURATION = "3c1440a866c0ec1ecdffb9c62da237523c25701ab893521410516ba91173c365"
RUNTIME = (
    ("accelerate", "1.8.1"),
    ("jinja2", "3.1.6"),
    ("numpy", "2.2.6"),
    ("peft", "0.16.0"),
    ("safetensors", "0.5.3"),
    ("tokenizers", "0.21.1"),
    ("torch", "2.14.1+cpu"),
    ("transformers", "4.53.0"),
)
SYSTEM = "Return the requested Reason response. Use the supplied units and reference identifiers."
_CONTROL_TOKENS = (
    "<think>",
    "</think>",
    "/think",
    "/no_think",
    "/system_override",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<tools>",
    "</tools>",
)


@dataclass(frozen=True)
class Candidate:
    model: str
    revision: str
    family: Family
    artifacts: tuple[tuple[str, str], ...]
    eos: tuple[int, ...]
    pad: int
    license: str = "Apache-2.0"


@dataclass(frozen=True)
class Profile:
    candidate: Candidate
    precision: Precision = "fp32"
    prompt_limit: int = 2048
    generation_limit: int = 1792
    context_limit: int = 4096
    threads: int = 4
    timeout_seconds: int = 600
    enable_thinking: bool = False
    attention: str = "sdpa"
    version: str = PROFILE_VERSION

    def __post_init__(self) -> None:
        if (
            not 0 < self.prompt_limit
            or not 0 < self.generation_limit
            or self.prompt_limit + self.generation_limit > self.context_limit
            or not 0 < self.threads
            or not 0 < self.timeout_seconds
            or self.enable_thinking
            or self.version != PROFILE_VERSION
            or self.precision not in ("fp32", "dynamic-int8")
        ):
            raise ValueError("invalid local Reason profile")

    @property
    def identity(self) -> str:
        return canonical_hash(
            {
                "profile": self,
                "python": PYTHON,
                "runtime": RUNTIME,
                "python_compiler": PYTHON_COMPILER,
                "torch_source_revision": TORCH_GIT,
                "torch_build_sha256": TORCH_CONFIGURATION,
                "platform": "Linux x86_64 CPU",
                "system_message": SYSTEM,
                "decoding": (
                    "greedy, one beam, stock logits, KV cache; no pretrained decode defaults"
                ),
                "int8": "in-memory FBGEMM dynamic qint8 for torch.nn.Linear",
            }
        )


def verify_artifacts(directory: Path, candidate: Candidate) -> None:
    expected = dict(candidate.artifacts)
    if (
        not expected
        or len(expected) != len(candidate.artifacts)
        or any(Path(name).name != name or not name for name in expected)
        or not directory.is_dir()
        or {path.name for path in directory.iterdir()} != expected.keys()
    ):
        raise ValueError("snapshot file inventory differs from the pinned profile")
    for name, expected_digest in candidate.artifacts:
        path = directory / name
        if path.is_symlink() or not path.is_file() or digest(path) != expected_digest:
            raise ValueError(f"snapshot artifact drift: {name}")


def runtime_identity() -> dict[str, str]:
    if (
        platform.python_implementation() != "CPython"
        or platform.python_version() != PYTHON
        or platform.python_compiler().strip() != PYTHON_COMPILER.strip()
        or platform.system() != "Linux"
        or platform.machine() != "x86_64"
    ):
        raise ValueError("host runtime differs from the pinned CPython Linux x86_64 profile")
    pin = dict(RUNTIME)
    actual = {name: metadata.version(name) for name in pin}
    if actual != pin:
        raise ValueError("model runtime dependencies differ from the pinned profile")
    return {"python": platform.python_version(), **actual}


def cuda_runtime_identity() -> dict[str, Any]:
    version = tuple(map(int, platform.python_version_tuple()[:2]))
    if (
        platform.python_implementation() != "CPython"
        or version < (3, 12)
        or platform.system() != "Linux"
        or platform.machine() != "x86_64"
    ):
        raise ValueError("CUDA runtime requires CPython 3.12+ on Linux x86_64")
    expected = dict(RUNTIME)
    expected.pop("torch")
    actual = {name: metadata.version(name) for name in expected}
    if actual != expected:
        raise ValueError("CUDA model runtime dependencies differ from the pinned profile")
    torch = import_module("torch")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("CUDA profile requires exactly one visible GPU")
    props = torch.cuda.get_device_properties(0)
    driver = (
        subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
        .splitlines()[0]
    )
    precision = cuda_precision()
    return {
        "python": platform.python_version(),
        **actual,
        "torch": metadata.version("torch"),
        "torch_git": str(torch.version.git_version),
        "torch_config_sha256": hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
        "cuda": str(torch.version.cuda),
        "gpu": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "vram_bytes": str(props.total_memory),
        "driver": driver,
        "precision": precision,
    }


def cuda_precision() -> str:
    torch = import_module("torch")
    name = torch.cuda.get_device_properties(0).name
    return "fp16" if "T4" in name else "bf16" if torch.cuda.is_bf16_supported() else "fp16"


def load_tokenizer(directory: Path, profile: Profile, *, device: str = "cpu") -> Any:
    verify_artifacts(directory, profile.candidate)
    runtime_identity() if device == "cpu" else cuda_runtime_identity()
    transformers = import_module("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(directory.resolve()), local_files_only=True, trust_remote_code=False, use_fast=True
    )
    if (
        not tokenizer.is_fast
        or tokenizer.pad_token_id != profile.candidate.pad
        or tokenizer.eos_token_id != profile.candidate.eos[0]
    ):
        raise ValueError("tokenizer backend or special token IDs differ")
    if profile.candidate.family == "smollm3":
        if tokenizer.chat_template != (directory / "chat_template.jinja").read_text():
            raise ValueError("loaded chat template differs from the pinned template")
    else:
        config = json.loads((directory / "tokenizer_config.json").read_text())
        if tokenizer.chat_template != config.get("chat_template") or not tokenizer.chat_template:
            raise ValueError("loaded chat template differs from the pinned template")
    return tokenizer


def _content(tokenizer: Any, text: str) -> None:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("prompt and target must contain text")
    marked = (
        token
        for token in tokenizer.get_added_vocab()
        if token.startswith("<|") and token.endswith("|>")
    )
    if any(token in text for token in (*tokenizer.all_special_tokens, *_CONTROL_TOKENS, *marked)):
        raise ValueError("prompt or target contains a template control token")


def render_prompt(tokenizer: Any, profile: Profile, prompt: str) -> str:
    _content(tokenizer, prompt)
    system = SYSTEM
    if profile.candidate.family == "smollm3":
        system = "/system_override /no_think " + system
    rendered: str = tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if "<think>\n\n</think>" not in rendered:
        raise ValueError("chat template did not produce the configured empty thinking scaffold")
    return rendered


def _encode(tokenizer: Any, text: str) -> list[int]:
    ids: list[int] = tokenizer.encode(text, add_special_tokens=False)
    return ids


class PromptBudgetError(ValueError):
    """The rendered prompt exceeds the pinned tokenizer budget."""


def encode_prompt(tokenizer: Any, profile: Profile, prompt: str) -> list[int]:
    ids = _encode(tokenizer, render_prompt(tokenizer, profile, prompt))
    if not ids or len(ids) > profile.prompt_limit:
        raise PromptBudgetError("formatted prompt exceeds the profile budget")
    return ids


def aligned_target(
    tokenizer: Any,
    profile: Profile,
    prompt: str,
    target: str,
) -> tuple[list[int], list[int]]:
    """Return the exact serving prefix and supervised tokens including one closing EOS."""
    _content(tokenizer, target)
    rendered = render_prompt(tokenizer, profile, prompt)
    prefix = _encode(tokenizer, rendered)
    packed = _encode(tokenizer, rendered + target + tokenizer.eos_token)
    tail = packed[len(prefix) :]
    if not prefix or len(prefix) > profile.prompt_limit:
        raise ValueError("formatted prompt exceeds the profile budget")
    if (
        packed[: len(prefix)] != prefix
        or not tail
        or tail[-1] != profile.candidate.eos[0]
        or any(token in profile.candidate.eos for token in tail[:-1])
        or tokenizer.decode(
            tail[:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        != target
    ):
        raise ValueError("train and serve token prefix or target round-trip differs")
    if len(tail) > profile.generation_limit or len(packed) > profile.context_limit:
        raise ValueError("supervised target exceeds the profile budget")
    return prefix, tail


def load_local(
    directory: Path, profile: Profile, *, device: str = "cpu", precision: str | None = None
) -> tuple[Any, Any]:
    precision = profile.precision if precision is None else precision
    if device not in ("cpu", "cuda") or precision not in ("fp32", "dynamic-int8", "fp16", "bf16"):
        raise ValueError("unsupported Reason device or precision")
    if device == "cuda":
        cuda_runtime_identity()
        if precision == "fp32":
            precision = cuda_precision()
    tokenizer = load_tokenizer(directory, profile, device=device)
    torch = import_module("torch")
    transformers = import_module("transformers")
    if (
        (device == "cpu" and torch.version.cuda is not None)
        or (device == "cpu" and torch.version.git_version != TORCH_GIT)
        or (
            device == "cpu"
            and hashlib.sha256(torch.__config__.show().encode()).hexdigest() != TORCH_CONFIGURATION
        )
    ):
        raise ValueError("the loaded PyTorch build differs from the pinned runtime")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA device requested but unavailable")
    if device == "cuda" and precision == "dynamic-int8":
        raise ValueError("dynamic int8 is supported only on CPU")
    if device == "cuda" and precision not in ("fp16", "bf16", "fp32"):
        raise ValueError("invalid CUDA precision")
    if device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction((total - 1024**3) / total, 0)
    torch.set_num_threads(profile.threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        str(directory.resolve()),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        torch_dtype=(
            torch.float32
            if device == "cpu"
            else {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[precision]
        ),
        low_cpu_mem_usage=True,
        attn_implementation=profile.attention,
        device_map={"": device},
    ).eval()
    if model.device.type != device or model.config.max_position_embeddings < profile.context_limit:
        raise ValueError("loaded model device or context differs from the profile")
    if profile.precision == "dynamic-int8":
        if "fbgemm" not in torch.backends.quantized.supported_engines:
            raise ValueError("the pinned int8 kernel is unavailable")
        torch.backends.quantized.engine = "fbgemm"
        torch.ao.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True
        )
        if not any(
            isinstance(layer, torch.ao.nn.quantized.dynamic.Linear) for layer in model.modules()
        ):
            raise ValueError("no dynamic int8 linear modules were loaded")
    return tokenizer, model


def generate(
    model: Any,
    tokenizer: Any,
    profile: Profile,
    prompt: str,
    *,
    max_new_tokens: int | None = None,
) -> dict[str, Any]:
    """Format text at the boundary, then run one bounded CPU sequence."""
    return _generate(
        model,
        tokenizer,
        profile,
        encode_prompt(tokenizer, profile, prompt),
        max_new_tokens=max_new_tokens,
    )


def _generate(
    model: Any,
    tokenizer: Any,
    profile: Profile,
    prompt: list[int],
    *,
    max_new_tokens: int | None = None,
    smoke_minimum: int = 0,
) -> dict[str, Any]:
    torch = import_module("torch")
    transformers = import_module("transformers")
    cap = profile.generation_limit if max_new_tokens is None else max_new_tokens
    if (
        not 0 < cap <= profile.generation_limit
        or not 0 <= smoke_minimum <= cap
        or not 0 < len(prompt) <= profile.prompt_limit
        or len(prompt) + cap > profile.context_limit
        or model.device.type not in ("cpu", "cuda")
    ):
        raise ValueError("generation request exceeds the CPU profile")
    tensor = torch.tensor([prompt], dtype=torch.long, device=model.device)
    started = time.monotonic()
    observed: list[float] = []
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)

    def deadline(input_ids: Any, scores: Any, **kwargs: Any) -> bool:
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        elapsed = time.monotonic() - started
        observed.append(elapsed)
        return elapsed >= profile.timeout_seconds

    config = transformers.GenerationConfig(
        do_sample=False,
        num_beams=1,
        use_cache=True,
        eos_token_id=list(profile.candidate.eos),
        pad_token_id=profile.candidate.pad,
        max_new_tokens=cap,
        min_new_tokens=smoke_minimum,
    )
    with torch.inference_mode():
        sequence = model.generate(
            tensor,
            attention_mask=torch.ones_like(tensor),
            generation_config=config,
            use_model_defaults=False,
            stopping_criteria=transformers.StoppingCriteriaList([deadline]),
        )
    elapsed = time.monotonic() - started
    full_ids: list[int] = sequence[0].tolist()
    ids = full_ids[len(prompt) :]
    if sequence.shape[0] != 1 or full_ids[: len(prompt)] != prompt or not 0 < len(ids) <= cap:
        raise ValueError("output sequence does not preserve the formatted input")
    if ids[-1] in profile.candidate.eos:
        reason = "eos"
    elif elapsed >= profile.timeout_seconds:
        reason = "deadline"
    elif len(ids) == cap:
        reason = "length"
    else:
        raise ValueError("generation ended without a known stopping condition")
    return {
        "token_ids": ids,
        "finish_reason": reason,
        "seconds": elapsed,
        "first_token_seconds": observed[0] if observed else elapsed,
        "last_decode_time_seconds": observed[-1] if observed else elapsed,
        "text": tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False),
    }


SMOLLM3 = Candidate(
    "HuggingFaceTB/SmolLM3-3B",
    "a07cc9a04f16550a088caea529712d1d335b0ac1",
    "smollm3",
    (
        ("chat_template.jinja", "3e0e275a527f249670056e0078e474eadbdd007c134b4fdfae5a7b3089702814"),
        ("config.json", "c72b1031274ff4626e434d0019e88e95a767460135db9ee492eb80652b786af1"),
        (
            "generation_config.json",
            "3458d62b3f9654f4bbe285223b0f4e5a1e67cae61c92bb6aeaadf04468bf9e01",
        ),
        (
            "model-00001-of-00002.safetensors",
            "e5eed4113a925264c33e3cdf76cd9f547c06a207ef2270914a7274a2bf685ffd",
        ),
        (
            "model-00002-of-00002.safetensors",
            "6c3ad90646457295723e4da5ee8afac47006e20407b122df5174693dd8d68a43",
        ),
        (
            "model.safetensors.index.json",
            "e3a7254c086c4a78f95ad5864f435d165ffed1ed8998326ce5107b4423c15b76",
        ),
        (
            "special_tokens_map.json",
            "12403efb970f069ba62ddf3b66166a27254be4a198166b61ad1ee604bd3a4515",
        ),
        ("tokenizer.json", "7b6a500b662a34eb3f0374db856ba4ad7de4c81040571d78dc0d357238930005"),
        (
            "tokenizer_config.json",
            "59a64b39f05ee0acf7479bbccf99a44d9e481c1a4a494eb03838ae3c35eb29be",
        ),
    ),
    (128012,),
    128012,
)

QWEN06 = Candidate(
    "Qwen/Qwen3-0.6B",
    "c1899de289a04d12100db370d81485cdf75e47ca",
    "qwen3",
    (
        ("LICENSE", "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
        ("config.json", "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd"),
        (
            "generation_config.json",
            "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
        ),
        ("model.safetensors", "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"),
        ("tokenizer.json", "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
        (
            "tokenizer_config.json",
            "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
        ),
    ),
    (151645, 151643),
    151643,
)


QWEN17 = Candidate(
    "Qwen/Qwen3-1.7B",
    "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "qwen3",
    (
        ("LICENSE", "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
        ("config.json", "1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197"),
        (
            "generation_config.json",
            "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
        ),
        (
            "model-00001-of-00002.safetensors",
            "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5",
        ),
        (
            "model-00002-of-00002.safetensors",
            "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9",
        ),
        (
            "model.safetensors.index.json",
            "0d660e94b165eb912669a5249dff44b83188c4777a07ddb9611fb78d91b0578d",
        ),
        ("tokenizer.json", "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
        (
            "tokenizer_config.json",
            "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
        ),
    ),
    (151645, 151643),
    151643,
)

CANDIDATES = {"smol3": SMOLLM3, "qwen06": QWEN06, "qwen17": QWEN17}
