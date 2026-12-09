"""Pinned Qwen GGUF inference through a temporary CPU-only Unix-socket server."""

from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

from dynamislm.serialization import canonical_hash
from projects.action.inference.a03_model_core import digest
from projects.reason.local_profile import QWEN17, Profile, encode_prompt, load_tokenizer

GGUF_SOURCE = "Qwen/Qwen3-1.7B-GGUF"
GGUF_REVISION = "90862c4b9d2787eaed51d12237eafdfe7c5f6077"
GGUF_FILE = "Qwen3-1.7B-Q8_0.gguf"
GGUF_SHA256 = "061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a"
LLAMA_REVISION = "0a59041a37667478c8dd35f5b37ed264455372ef"
LLAMA_BINARY_SHA256 = "2ebf8f5541a5ba931e5c45cfac1ffc81b992bf98a8af556b4a259a98979a7941"
SERVER_FLAGS = (
    "--offline",
    "--no-ui",
    "--parallel",
    "1",
    "--device",
    "none",
    "--no-op-offload",
    "--gpu-layers",
    "0",
    "--no-context-shift",
    "--no-warmup",
    "--batch-size",
    "256",
    "--ubatch-size",
    "128",
    "--flash-attn",
    "on",
    "--cache-type-k",
    "f16",
    "--cache-type-v",
    "f16",
)
DECODE = {
    "temperature": 0.0,
    "top_k": 1,
    "top_p": 1.0,
    "min_p": 0.0,
    "repeat_penalty": 1.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "samplers": ("temperature",),
    "seed": 0,
    "cache_prompt": False,
    "return_tokens": True,
    "stream": False,
    "stop": (),
}


@dataclass(frozen=True)
class GgufProfile:
    native: Profile
    version: str = "reason-local-gguf/1.0.0"

    @property
    def identity(self) -> str:
        return canonical_hash(
            {
                "version": self.version,
                "native_profile": self.native.identity,
                "quantized_snapshot": (GGUF_SOURCE, GGUF_REVISION, GGUF_FILE, GGUF_SHA256),
                "llama_server": (LLAMA_REVISION, LLAMA_BINARY_SHA256),
                "server_flags": SERVER_FLAGS,
                "transport": "owner-only Unix socket, raw tokenizer IDs, no chat rendering",
                "decode": DECODE,
            }
        )


PRIMARY_PROFILE = GgufProfile(Profile(QWEN17))


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: Path, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(self.timeout)
            sock.connect(str(self.path))
        except OSError:
            sock.close()
            raise
        self.sock = sock


def _request(
    socket_path: Path,
    path: str,
    payload: dict[str, Any] | None,
    timeout: float,
) -> dict[str, Any]:
    connection = _UnixConnection(socket_path, timeout)
    try:
        if payload is None:
            connection.request("GET", path)
        else:
            connection.request(
                "POST",
                path,
                json.dumps(payload),
                {"Content-Type": "application/json"},
            )
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"local engine rejected {path} with status {response.status}")
        raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError("local engine response exceeds the profile byte limit")
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise ValueError("local engine returned an invalid response")
        return result
    finally:
        connection.close()


def _verify_file(path: Path, expected: str) -> None:
    if not expected or path.is_symlink() or not path.is_file() or digest(path) != expected:
        raise ValueError(f"pinned GGUF runtime artifact drift: {path.name}")


class ContextTruncatedError(ValueError):
    """The server reported truncation despite the pinned context settings."""


@dataclass(frozen=True)
class LocalGguf:
    profile: GgufProfile
    tokenizer: Any
    socket_path: Path
    pid: int
    load_seconds: float

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        native = self.profile.native
        ids = encode_prompt(self.tokenizer, native, prompt)
        cap = native.generation_limit if max_new_tokens is None else max_new_tokens
        return self._complete(ids, cap, timeout_seconds=timeout_seconds)

    def _complete(
        self,
        ids: list[int],
        cap: int,
        *,
        engineering_length_probe: bool = False,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        native = self.profile.native
        if (
            not 0 < len(ids) <= native.prompt_limit
            or not 0 < cap <= native.generation_limit
            or len(ids) + cap > native.context_limit
        ):
            raise ValueError("GGUF request exceeds the frozen context or generation budget")
        timeout = native.timeout_seconds if timeout_seconds is None else timeout_seconds
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("GGUF request requires a positive finite timeout")
        started = time.monotonic()
        result = _request(
            self.socket_path,
            "/completion",
            {**DECODE, "prompt": ids, "n_predict": cap, "ignore_eos": engineering_length_probe},
            min(timeout, native.timeout_seconds),
        )
        tokens = result.get("tokens")
        stop = result.get("stop_type")
        predicted = result.get("tokens_predicted")
        if result.get("truncated") is True:
            raise ContextTruncatedError(
                "GGUF response does not preserve the prompt and stopping contract"
            )
        if (
            result.get("truncated") is not False
            or result.get("tokens_evaluated") != len(ids)
            or stop not in ("eos", "limit")
            or not isinstance(tokens, list)
            or any(type(token) is not int for token in tokens)
            or type(predicted) is not int
            or not 0 < predicted <= cap
            or (len(tokens) != predicted and not (stop == "eos" and len(tokens) == predicted - 1))
            or (stop == "limit" and predicted != cap)
            or (engineering_length_probe and stop != "limit")
        ):
            raise ValueError("GGUF response does not preserve the prompt and stopping contract")
        timings = result["timings"]
        return {
            "token_ids": tokens,
            "new_tokens": predicted,
            "finish_reason": "eos" if stop == "eos" else "length",
            "seconds": time.monotonic() - started,
            "prompt_seconds": timings["prompt_ms"] / 1000,
            "decode_tokens_per_second": timings["predicted_per_second"],
            "text": self.tokenizer.decode(
                tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
            ),
        }


@contextmanager
def open_gguf(
    native_directory: Path,
    weights: Path,
    binary: Path,
    profile: GgufProfile = PRIMARY_PROFILE,
) -> Iterator[LocalGguf]:
    """Create a single private offline engine and terminate it on exit or error."""
    started = time.monotonic()
    _verify_file(weights, GGUF_SHA256)
    _verify_file(binary, LLAMA_BINARY_SHA256)
    tokenizer = load_tokenizer(native_directory, profile.native)
    native = profile.native
    with tempfile.TemporaryDirectory(prefix="reason-cpu-") as temp:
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
                    str(weights.resolve()),
                    "--host",
                    str(socket_path),
                    "--ctx-size",
                    str(native.context_limit),
                    "--threads",
                    str(native.threads),
                    "--threads-batch",
                    str(native.threads),
                    *SERVER_FLAGS,
                ],
                cwd=work,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
            )
            try:
                deadline = time.monotonic() + 90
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
                    raise RuntimeError("pinned GGUF engine did not become ready offline")
                yield LocalGguf(
                    profile, tokenizer, socket_path, process.pid, time.monotonic() - started
                )
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
