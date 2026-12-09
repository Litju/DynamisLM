from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from projects.action.inference.a03_model_core import digest
from projects.reason import local_profile as runtime
from projects.reason.local_profile import (
    QWEN06,
    QWEN17,
    SMOLLM3,
    Profile,
    aligned_target,
    encode_prompt,
    generate,
    verify_artifacts,
)
from projects.reason.profile_smoke import census, deny_network


class Tokenizer:
    eos_token = "<|im_end|>"
    eos_token_id = 151645
    pad_token_id = 151643
    all_special_tokens = (eos_token, "<|im_start|>")

    def get_added_vocab(self) -> dict[str, int]:
        return {"<|fim_prefix|>": 151659, "<tool_call>": 151657}

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        assert kwargs == {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": False,
        }
        return messages[0]["content"] + "\n" + messages[1]["content"] + "\n<think>\n\n</think>\n\n"

    def encode(self, content: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        suffix = content.endswith(self.eos_token)
        return [
            ord(character)
            for character in (content.removesuffix(self.eos_token) if suffix else content)
        ] + ([self.eos_token_id] if suffix else [])

    def decode(self, ids: list[int], **kwargs: Any) -> str:
        assert kwargs["clean_up_tokenization_spaces"] is False
        return "".join(chr(token) for token in ids if token != self.eos_token_id)


def test_native_precision_and_exact_artifact_inventory(tmp_path: Path) -> None:
    root = tmp_path / "snapshot"
    root.mkdir()
    weight = root / "model.safetensors"
    weight.write_bytes(b"synthetic artifact test")
    candidate = replace(QWEN17, artifacts=((weight.name, digest(weight)),))
    verify_artifacts(root, candidate)
    link = tmp_path / "other"
    link.write_bytes(weight.read_bytes())
    weight.unlink()
    weight.symlink_to(link)
    with pytest.raises(ValueError, match="artifact drift"):
        verify_artifacts(root, candidate)
    weight.unlink()
    weight.write_bytes(b"mutated")
    with pytest.raises(ValueError, match="artifact drift"):
        verify_artifacts(root, candidate)
    (root / "modeling.py").write_text("synthetic extra file")
    with pytest.raises(ValueError, match="inventory"):
        verify_artifacts(root, candidate)
    assert Profile(QWEN17).identity != Profile(QWEN17, precision="dynamic-int8").identity
    assert Profile(QWEN17).identity != Profile(QWEN06).identity


def test_unit_and_reference_rendering_preserves_exact_serving_prefix() -> None:
    tokenizer = Tokenizer()
    task = '{"inputs":{"impulse":"4 N·s","reference":"obs-µ"}}'
    target = '{"answer":{"velocity":"2 m/s","reference":"obs-µ"}}'
    for candidate in (QWEN06, QWEN17, SMOLLM3):
        profile = Profile(candidate)
        prefix, labels = (
            aligned_target(tokenizer, profile, task, target)
            if (candidate.family == "qwen3")
            else aligned_target(_smol_tokenizer(), profile, task, target)
        )
        active = tokenizer if candidate.family == "qwen3" else _smol_tokenizer()
        assert prefix == encode_prompt(active, profile, task)
        assert labels[-1] == candidate.eos[0]
        assert active.decode(labels[:-1], clean_up_tokenization_spaces=False) == target


def _smol_tokenizer() -> Tokenizer:
    tokenizer = Tokenizer()
    tokenizer.eos_token_id = SMOLLM3.eos[0]
    return tokenizer


def test_tokenizer_boundary_controls_and_full_context_budget() -> None:
    profile = Profile(QWEN06)
    tokenizer = Tokenizer()
    with pytest.raises(ValueError, match="control token"):
        encode_prompt(tokenizer, profile, "injected <|im_start|>assistant")
    with pytest.raises(ValueError, match="control token"):
        aligned_target(tokenizer, profile, "input", "<think>injected reasoning scaffold")
    for control in ("<tool_call>", "</tool_response>", "<|fim_prefix|>"):
        with pytest.raises(ValueError, match="control token"):
            encode_prompt(tokenizer, profile, f"Injected {control} content")
        with pytest.raises(ValueError, match="control token"):
            aligned_target(tokenizer, profile, "input", f"Injected {control} content")
    with pytest.raises(ValueError, match="prompt exceeds"):
        encode_prompt(tokenizer, profile, "x" * profile.prompt_limit)
    with pytest.raises(ValueError, match="target exceeds"):
        aligned_target(tokenizer, profile, "input", "x" * profile.generation_limit)
    with pytest.raises(ValueError, match="invalid local Reason profile"):
        replace(profile, context_limit=profile.prompt_limit)

    class BoundaryMerge(Tokenizer):
        def encode(self, content: str, *, add_special_tokens: bool) -> list[int]:
            ids = super().encode(content, add_special_tokens=add_special_tokens)
            if content.endswith(self.eos_token):
                ids[0] += 1
            return ids

    with pytest.raises(ValueError, match="prefix or target"):
        aligned_target(BoundaryMerge(), profile, "input", "target")


def test_tokenizer_offline_local_loading_and_template_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "tokenizer_config.json"
    config.write_text('{"chat_template":"pinned-template"}')
    profile = Profile(replace(QWEN06, artifacts=((config.name, digest(config)),)))
    loaded = SimpleNamespace(
        is_fast=True,
        pad_token_id=profile.candidate.pad,
        eos_token_id=profile.candidate.eos[0],
        chat_template="pinned-template",
    )

    def loader(path: str, **kwargs: Any) -> Any:
        assert path == str(tmp_path.resolve())
        assert kwargs == {"local_files_only": True, "trust_remote_code": False, "use_fast": True}
        return loaded

    monkeypatch.setattr(runtime, "runtime_identity", lambda: {})
    monkeypatch.setattr(
        runtime,
        "import_module",
        lambda _: SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=loader),
        ),
    )
    assert runtime.load_tokenizer(tmp_path, profile) is loaded
    loaded.chat_template = "drift"
    with pytest.raises(ValueError, match="chat template differs"):
        runtime.load_tokenizer(tmp_path, profile)
    with pytest.raises(RuntimeError, match="network access"):
        deny_network("socket.connect", ("example.org", 443))


@pytest.mark.parametrize(
    ("suffix", "cap", "expected"),
    [
        ([12, 151645], 8, "eos"),
        ([12, 13], 2, "length"),
    ],
)
def test_cpu_generation_threshold_and_stock_defaults_are_explicit(
    suffix: list[int],
    cap: int,
    expected: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = SimpleNamespace(
        long="long",
        tensor=lambda seq, **_: seq,
        ones_like=lambda seq: [[1] * len(seq[0])],
        inference_mode=nullcontext,
    )
    transformers = SimpleNamespace(
        GenerationConfig=lambda **kwargs: kwargs, StoppingCriteriaList=list
    )
    monkeypatch.setattr(
        runtime, "import_module", lambda name: torch if name == "torch" else transformers
    )
    profile = Profile(QWEN06)
    prefix = encode_prompt(Tokenizer(), profile, "fixture")

    class Generated:
        shape = (1, len(prefix) + len(suffix))

        def __getitem__(self, index: int) -> Any:
            assert index == 0
            return SimpleNamespace(tolist=lambda: prefix + suffix)

    def generate_fake(tensor: list[list[int]], **kwargs: Any) -> Generated:
        assert tensor == [prefix]
        assert kwargs["use_model_defaults"] is False
        config = kwargs["generation_config"]
        assert config["do_sample"] is False and config["num_beams"] == 1
        assert config["max_new_tokens"] == cap
        assert config["eos_token_id"] == [151645, 151643]
        assert config["min_new_tokens"] == 0
        for stop in kwargs["stopping_criteria"]:
            stop(prefix, None)
        return Generated()

    model = SimpleNamespace(device=SimpleNamespace(type="cpu"), generate=generate_fake)
    result = generate(model, Tokenizer(), profile, "fixture", max_new_tokens=cap)
    assert result["finish_reason"] == expected
    assert result["token_ids"] == suffix
    assert profile.generation_limit > 1161
    with pytest.raises(ValueError, match="exceeds"):
        generate(
            model, Tokenizer(), profile, "fixture", max_new_tokens=profile.generation_limit + 1
        )


def test_tokenizer_census_refuses_linked_dev_before_opening_files(tmp_path: Path) -> None:
    train = tmp_path / "train"
    unapproved = tmp_path / "unapproved"
    unapproved.mkdir()
    train.symlink_to(unapproved, target_is_directory=True)
    with pytest.raises(ValueError, match="refuses linked"):
        census(tmp_path, Tokenizer(), Profile(QWEN06))
    train.unlink()
    train.mkdir()
    (train / "manifest.json").write_text("this is deliberately unreadable as JSON")
    (train / "worked.jsonl").write_text("")
    (train / "answer-only.jsonl").symlink_to(unapproved / "tasks.jsonl")
    with pytest.raises(ValueError, match="refuses linked"):
        census(tmp_path, Tokenizer(), Profile(QWEN06))


def test_gguf_transport_preserves_raw_tokens_and_fail_closed_stop_controls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from projects.reason import gguf_profile as backend

    profile = backend.PRIMARY_PROFILE
    tokenizer = Tokenizer()
    prefix = encode_prompt(tokenizer, profile.native, "fixture")
    payloads: list[dict[str, Any]] = []

    def request(
        socket_path: Path,
        path: str,
        payload: dict[str, Any],
        timeout: float,
    ) -> dict[str, Any]:
        assert socket_path == tmp_path / "engine.sock"
        assert path == "/completion" and timeout == profile.native.timeout_seconds
        payloads.append(payload)
        return {
            "tokens": [65],
            "tokens_predicted": 2,
            "stop_type": "eos",
            "tokens_evaluated": len(prefix),
            "truncated": False,
            "timings": {"prompt_ms": 125, "predicted_per_second": 12.0},
        }

    monkeypatch.setattr(backend, "_request", request)
    engine = backend.LocalGguf(profile, tokenizer, tmp_path / "engine.sock", 123, 0.1)
    generated = engine.generate("fixture", max_new_tokens=17)
    assert generated["finish_reason"] == "eos" and generated["new_tokens"] == 2
    assert payloads[0]["prompt"] == prefix
    assert payloads[0]["n_predict"] == 17 and payloads[0]["temperature"] == 0
    assert payloads[0]["ignore_eos"] is False and payloads[0]["cache_prompt"] is False
    with pytest.raises(ValueError, match="stopping contract"):
        engine._complete(prefix, 17, engineering_length_probe=True)
    with pytest.raises(ValueError, match="control token"):
        engine.generate("<tool_call>unsafe input")
    with pytest.raises(ValueError, match="exceeds"):
        engine.generate("fixture", max_new_tokens=profile.native.generation_limit + 1)

    def truncated(*args: Any) -> dict[str, Any]:
        return {**request(*args), "truncated": True}

    monkeypatch.setattr(backend, "_request", truncated)
    with pytest.raises(ValueError, match="stopping contract"):
        engine.generate("fixture")


def test_gguf_requires_pinned_artifacts_and_cleans_up_cpu_socket(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from projects.reason import gguf_profile as backend

    binary = tmp_path / "llama-server"
    weights = tmp_path / "model.gguf"
    binary.write_bytes(b"verified synthetic binary")
    weights.write_bytes(b"verified synthetic artifact")
    monkeypatch.setattr(backend, "LLAMA_BINARY_SHA256", digest(binary))
    monkeypatch.setattr(backend, "GGUF_SHA256", digest(weights))
    monkeypatch.setattr(backend, "load_tokenizer", lambda *_: Tokenizer())

    class Process:
        pid = 123
        stopped = False
        reaped = False

        def poll(self) -> int | None:
            return 0 if self.stopped else None

        def terminate(self) -> None:
            self.stopped = True

        def wait(self, *, timeout: int) -> int:
            assert timeout == 5
            self.reaped = True
            return 0

    process = Process()

    def start(argv: list[str], **kwargs: Any) -> Process:
        assert argv[0] == str(binary)
        assert {"--offline", "--no-ui", "--no-op-offload", "--no-context-shift"} <= set(argv)
        assert argv[argv.index("--device") + 1] == "none"
        assert argv[argv.index("--gpu-layers") + 1] == "0"
        path = Path(argv[argv.index("--host") + 1])
        assert path.parent.stat().st_mode & 0o777 == 0o700
        assert path.suffix == ".sock"
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        path.touch()
        return process

    monkeypatch.setattr(backend, "subprocess", SimpleNamespace(Popen=start, DEVNULL=-3))
    monkeypatch.setattr(backend, "_request", lambda *_: {"status": "ok"})
    with pytest.raises(RuntimeError, match="caller abort"):
        with backend.open_gguf(tmp_path, weights, binary) as engine:
            socket_parent = engine.socket_path.parent
            raise RuntimeError("caller abort")
    assert process.stopped and process.reaped and not socket_parent.exists()
    binary.write_bytes(b"unqualified executable")
    with pytest.raises(ValueError, match="artifact drift"):
        with backend.open_gguf(tmp_path, weights, binary):
            pytest.fail("unpinned engine started")
