"""Deterministic C09 engineering transport. Its outputs are authored public fixtures."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from projects.reason.contracts import Quantity
from projects.reason.environments import Environment
from projects.reason.evaluation import EvaluationArm, Treatment
from projects.reason.gguf_profile import PRIMARY_PROFILE, LocalGguf
from projects.reason.sft import SupervisionArm
from projects.reason.supervision import _json, _targets


class ScriptedTokenizer:
    """Reversible packing keeps the fixture inside the accepted context limits."""

    eos_token = "<|im_end|>"
    eos_token_id = PRIMARY_PROFILE.native.candidate.eos[0]
    all_special_tokens = (eos_token, "<|im_start|>")

    def get_added_vocab(self) -> dict[str, int]:
        return {self.eos_token: self.eos_token_id, "<|im_start|>": 151644}

    def apply_chat_template(self, messages: list[dict[str, str]], **_: object) -> str:
        return "\n".join(message["content"] for message in messages) + "\n<think>\n\n</think>\n"

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        eos = text.endswith(self.eos_token)
        raw = (text.removesuffix(self.eos_token) if eos else text).encode()
        tokens = [
            (1 << 40) + int.from_bytes(b"\x01" + raw[index : index + 4])
            for index in range(0, len(raw), 4)
        ]
        if eos:
            tokens.append(self.eos_token_id)
        return tokens

    def decode(self, tokens: list[int] | tuple[int, ...], **_: object) -> str:
        raw = bytearray()
        for token in tokens:
            if token != self.eos_token_id:
                packed = token - (1 << 40)
                raw.extend(packed.to_bytes((packed.bit_length() + 7) // 8)[1:])
        return raw.decode(errors="replace")


def responses(case: Environment, treatment: Treatment) -> tuple[str, ...]:
    answer, worked = _targets(case.worked_solutions[0])
    final = _json(answer if treatment.target is SupervisionArm.ANSWER_ONLY else worked).decode()
    if treatment.arm is not EvaluationArm.AUTONOMOUS:
        return (final,)
    return (_json({"tool": fixture_request(case)}).decode(), final)


def fixture_request(case: Environment) -> dict[str, object]:
    visible = next(item.id for item in case.task.inputs if isinstance(item.value, Quantity))
    return {"operation": "calculate", "input_ids": [visible], "expression": visible}


@dataclass(frozen=True)
class ScriptedEngine(LocalGguf):
    responses: Iterator[str]

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        text = next(self.responses)
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        tokens.append(self.tokenizer.eos_token_id)
        if max_new_tokens is not None and len(tokens) > max_new_tokens:
            tokens = tokens[:max_new_tokens]
            text = self.tokenizer.decode(tokens)
            reason = "length"
        else:
            reason = "eos"
        return {
            "token_ids": tokens,
            "text": text,
            "finish_reason": reason,
            "new_tokens": len(tokens),
        }
