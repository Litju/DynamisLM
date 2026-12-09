"""Offline C05 engineering smoke and tokenizer-only census for train and development."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import socket
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from projects.action.inference.a03_model_core import digest
from projects.reason.gguf_profile import PRIMARY_PROFILE, _request, open_gguf
from projects.reason.local_profile import (
    CANDIDATES,
    PROFILE_VERSION,
    Profile,
    _generate,
    aligned_target,
    encode_prompt,
    load_local,
    load_tokenizer,
    render_prompt,
    runtime_identity,
)

SHORT = "This is a local transport test. Reply with exactly the single word READY."
LONG_HEADER = (
    "This is a local transport benchmark with fictional parcel labels. "
    "Output a numbered list of placeholder letters. No factual answer is needed."
)
SMOKE_PROMPT_MINIMUM = 1450
SMOKE_PROMPT_MAXIMUM = 1536
SMOKE_DECODE = 192
C04_MANIFESTS = {
    "train": "e5b708c9c8b0eb4628409f286b6ff377a15e9155ccb5f517435e2703d6e08602",
    "development": "15fe04dc4f6ae3c160febee72cc4112f5aaec283390fbabb3dd0e7a255b45be9",
}
UNIT_PROMPT = 'Tokenizer fixture only: {"reference":"obs-µ","units":["N·s","m/s²","kg"]}'

NATIVE_REFERENCE_DECODE = 64


def _text(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def deny_network(event: str, args: tuple[object, ...]) -> None:
    if event == "socket.connect" and isinstance(args[0], socket.socket):
        if args[0].family == socket.AF_UNIX:
            return
    if event in ("socket.connect", "socket.getaddrinfo"):
        raise RuntimeError("engineering smoke attempted network access")


def census(directory: Path, tokenizer: Any, profile: Profile) -> dict[str, Any]:
    """Read only the two development partitions and tokenize without loading a model."""
    if directory.resolve() != directory.absolute() or not directory.is_dir():
        raise ValueError("tokenizer census requires a real C04 directory")
    receipt: dict[str, Any] = {}
    for split in ("train", "development"):
        root = directory / split
        paths = tuple(
            root / name for name in ("manifest.json", "answer-only.jsonl", "worked.jsonl")
        )
        if (
            root.is_symlink()
            or not root.is_dir()
            or any(
                path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1
                for path in paths
            )
        ):
            raise ValueError("tokenizer census refuses linked or missing development files")
        raw = (root / "manifest.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != C04_MANIFESTS[split]:
            raise ValueError("tokenizer census did not receive the pinned C04 manifest")
        manifest = json.loads(raw)
        if manifest["split"] != split or manifest["version"] != "reason-c04-corpus/1.0.0":
            raise ValueError("tokenizer census input is not the expected development partition")
        counts: dict[str, list[int]] = {"prompt": [], "answer-only": [], "worked": []}
        prompts: list[tuple[str, str, list[int]]] = []
        for arm in ("answer-only", "worked"):
            path = root / f"{arm}.jsonl"
            if "sha256:" + digest(path) != manifest["files"][path.name]:
                raise ValueError("tokenizer census input differs from its C04 manifest")
            bindings = []
            for line in path.read_text().splitlines():
                row = json.loads(line)
                rendered, target = _text(row["prompt"]), _text(row["target"])
                prefix, suffix = aligned_target(tokenizer, profile, rendered, target)
                bindings.append((row["key"], rendered, prefix))
                counts[arm].append(len(suffix))
                if arm == "answer-only":
                    counts["prompt"].append(len(prefix))
            if arm == "answer-only":
                prompts = bindings
            elif bindings != prompts:
                raise ValueError("C04 paired prompt or token prefixes differ")
        receipt[split] = {
            "manifest_sha256": C04_MANIFESTS[split],
            "rows": len(prompts),
            "counts_sorted": {key: sorted(values) for key, values in counts.items()},
        }
    return receipt


def _long_prompt(
    tokenizer: Any,
    profile: Profile,
    *,
    capacity: bool = False,
) -> str:
    lower = profile.prompt_limit - 32 if capacity else SMOKE_PROMPT_MINIMUM
    upper = profile.prompt_limit if capacity else SMOKE_PROMPT_MAXIMUM
    lines = [LONG_HEADER]
    for index in range(1000):
        lines.append(f"Parcel {index:03d}: placeholder red square, blue circle, white label.")
        fixture = "\n".join(lines)
        ids = encode_prompt(tokenizer, profile, fixture)
        if len(ids) >= lower:
            if len(ids) > upper:
                raise ValueError("engineering fixture missed its prompt length window")
            return fixture
    raise ValueError("could not produce the engineering workload")


def _summary(result: dict[str, Any], ids: list[int]) -> dict[str, Any]:
    generated = len(result["token_ids"])
    first = result["first_token_seconds"]
    decode_seconds = result["last_decode_time_seconds"] - first
    return {
        "prompt_tokens": len(ids),
        "new_tokens": generated,
        "finish": result["finish_reason"],
        "first_token_seconds": round(first, 4),
        "total_seconds": round(result["seconds"], 4),
        "decode_tokens_per_second": round((generated - 1) / decode_seconds, 4)
        if generated > 1 and decode_seconds > 0
        else None,
        "output_id_sha256": hashlib.sha256(_text(result["token_ids"]).encode()).hexdigest(),
    }


def _quantized_digest(model: Any) -> dict[str, Any]:
    import torch  # type: ignore[import-not-found]

    signature = hashlib.sha256()
    count = 0
    for name, layer in model.named_modules():
        if not isinstance(layer, torch.ao.nn.quantized.dynamic.Linear):
            continue
        weight = layer.weight()
        signature.update(
            _text([name, list(weight.shape), weight.q_scale(), weight.q_zero_point()]).encode()
        )
        signature.update(weight.int_repr().numpy().tobytes(order="C"))
        count += 1
    return {"linear_modules": count, "weight_sha256": signature.hexdigest()}


def smoke(directory: Path, profile: Profile) -> dict[str, Any]:
    started = time.monotonic()
    tokenizer, model = load_local(directory, profile)
    load_seconds = time.monotonic() - started
    targets = {
        name: sum(module.endswith("." + name) for module, _ in model.named_modules())
        for name in ("q_proj", "k_proj", "v_proj", "o_proj")
    }
    if any(count != model.config.num_hidden_layers for count in targets.values()):
        raise ValueError("architecture does not expose the expected attention projection names")
    short = encode_prompt(tokenizer, profile, SHORT)
    long = encode_prompt(tokenizer, profile, _long_prompt(tokenizer, profile))
    a = _generate(model, tokenizer, profile, short, max_new_tokens=32)
    long_cap = (
        NATIVE_REFERENCE_DECODE
        if profile.precision == "fp32" and profile.candidate == CANDIDATES["smol3"]
        else SMOKE_DECODE
    )
    b = _generate(model, tokenizer, profile, long, max_new_tokens=long_cap, smoke_minimum=long_cap)
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    quantized = _quantized_digest(model) if profile.precision == "dynamic-int8" else None
    return {
        "version": PROFILE_VERSION,
        "profile_hash": profile.identity,
        "model": profile.candidate.model,
        "revision": profile.candidate.revision,
        "precision": profile.precision,
        "threads": profile.threads,
        "runtime": runtime_identity(),
        "attention_target_counts": targets,
        "loaded_chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "load_seconds": round(load_seconds, 4),
        "peak_rss_kib": peak_rss,
        "short": _summary(a, short),
        "long": _summary(b, long),
        "quantized_materialization": quantized,
        "engineering_only": True,
    }


def _gguf_smoke(
    directory: Path,
    weights: Path,
    binary: Path,
    *,
    capacity: bool = False,
) -> dict[str, Any]:
    profile = PRIMARY_PROFILE
    native = profile.native
    with open_gguf(directory, weights, binary, profile) as engine:
        short = encode_prompt(engine.tokenizer, native, SHORT)
        long_text = _long_prompt(engine.tokenizer, native, capacity=capacity)
        long = encode_prompt(engine.tokenizer, native, long_text)
        for fixture, expected_ids in (
            (SHORT, short),
            (UNIT_PROMPT, encode_prompt(engine.tokenizer, native, UNIT_PROMPT)),
            (long_text, long),
        ):
            expected = _request(
                engine.socket_path,
                "/tokenize",
                {
                    "content": render_prompt(engine.tokenizer, native, fixture),
                    "add_special": False,
                    "parse_special": True,
                },
                15,
            )["tokens"]
            if expected != expected_ids:
                raise ValueError("GGUF and native tokenizers differ on the engineering fixture")
        a = engine._complete(short, 32)
        cap = native.generation_limit if capacity else SMOKE_DECODE
        b = engine._complete(long, cap, engineering_length_probe=True)
        status = Path(f"/proc/{engine.pid}/status").read_text().splitlines()
        peak_kib = next(int(line.split()[1]) for line in status if line.startswith("VmHWM:"))

        def report(result: dict[str, Any], ids: list[int]) -> dict[str, Any]:
            return {
                "prompt_tokens": len(ids),
                "new_tokens": result["new_tokens"],
                "finish": result["finish_reason"],
                "prompt_seconds": round(result["prompt_seconds"], 4),
                "total_seconds": round(result["seconds"], 4),
                "decode_tokens_per_second": round(result["decode_tokens_per_second"], 4),
                "output_id_sha256": hashlib.sha256(_text(result["token_ids"]).encode()).hexdigest(),
            }

        return {
            "engineering_only": True,
            "profile_hash": profile.identity,
            "load_seconds": round(engine.load_seconds, 4),
            "server_peak_rss_kib": peak_kib,
            "renderer_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "runtime": runtime_identity(),
            "native_gguf_tokenizer_parity_probes": 3,
            "full_budget_probe": capacity,
            "short": report(a, short),
            "long": report(b, long),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=tuple(CANDIDATES), required=True)
    parser.add_argument("--model-directory", type=Path, required=True)
    parser.add_argument("--precision", choices=("fp32", "dynamic-int8"), default="fp32")
    parser.add_argument("--gguf-weights", type=Path)
    parser.add_argument("--llama-binary", type=Path)
    parser.add_argument("--capacity", action="store_true")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--count-c04", type=Path)
    args = parser.parse_args()
    precision: Literal["fp32", "dynamic-int8"] = args.precision
    profile = replace(Profile(CANDIDATES[args.candidate]), precision=precision)
    sys.addaudithook(deny_network)
    if args.gguf_weights or args.llama_binary or args.capacity:
        if not (
            args.smoke
            and args.gguf_weights
            and args.llama_binary
            and args.candidate == "qwen17"
            and args.precision == "fp32"
        ):
            parser.error(
                "GGUF smoke requires the Qwen 1.7B profile, GGUF weights and engine binary"
            )
        print(
            json.dumps(
                _gguf_smoke(
                    args.model_directory,
                    args.gguf_weights,
                    args.llama_binary,
                    capacity=args.capacity,
                ),
                sort_keys=True,
                indent=2,
            )
        )
        return
    if args.smoke:
        result = smoke(args.model_directory, profile)
    else:
        tokenizer = load_tokenizer(args.model_directory, profile)
        result = {
            "profile_hash": profile.identity,
            "counts": census(args.count_c04, tokenizer, profile),
        }
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
