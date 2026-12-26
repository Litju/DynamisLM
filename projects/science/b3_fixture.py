"""A SYNTHETIC stand-in for the student, used to rehearse the B3 pipeline on a CPU.

Its replies are scripted and its "model" is a table of 97 numbers. It proves that prompts, seeds,
accounting, gates, grading and replay fit together. It says nothing about what Qwen would learn.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from projects.science.student_worker import IGNORE, STOP_IDS, Example, Recipe, Slot, slot_seed

BUCKETS = 97
_START = 151644


class ToyTokenizer:
    """Characters as tokens, with Qwen's chat layout and special tokens."""

    all_special_ids = (_START, *STOP_IDS)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        names = {"<|im_start|>": _START, "<|im_end|>": STOP_IDS[0], "<|endoftext|>": STOP_IDS[1]}
        out: list[int] = []
        for part in re.split(r"(<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>)", text):
            out += [names[part]] if part in names else [ord(c) for c in part]
        return out

    def decode(self, tokens: Sequence[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(t) for t in tokens if t not in self.all_special_ids)

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, str]],
        tokenize: bool = True,
        add_generation_prompt: bool = False,
    ) -> list[int]:
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return self.encode(text + ("<|im_start|>assistant\n" if add_generation_prompt else ""))


class ToyEngine:
    """A softmax over buckets with real gradients, and optional simulated FP16 overflow."""

    def __init__(self, recipe: Recipe, *, overflow_above: float = math.inf) -> None:
        self.weights = [0.0] * BUCKETS
        self.gradient = [0.0] * BUCKETS
        self.decay = recipe.weight_decay
        self.overflow_above = overflow_above
        self.overflowed = False
        self.foundation = "synthetic"

    def begin(self, seed: int) -> None:
        self.gradient, self.overflowed = [0.0] * BUCKETS, False

    def backward(self, example: Example, denominator: int, scale: float) -> float:
        top = max(self.weights)
        exponent = [math.exp(w - top) for w in self.weights]
        total = math.fsum(exponent)
        loss = 0.0
        for label in example.labels:
            if label == IGNORE:
                continue
            target = label % BUCKETS
            loss -= self.weights[target] - top - math.log(total)
            for bucket in range(BUCKETS):
                probability = exponent[bucket] / total
                self.gradient[bucket] += (probability - (bucket == target)) * scale / denominator
        self.overflowed |= scale > self.overflow_above
        return loss

    def gradient_norm(self, scale: float) -> float:
        self.gradient = [g / scale for g in self.gradient]
        return math.inf if self.overflowed else math.hypot(*self.gradient)

    def step(self, rate: float, clip: float) -> None:
        self.weights = [
            w * (1 - rate * self.decay) - rate * clip * g
            for w, g in zip(self.weights, self.gradient, strict=True)
        ]

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.weights).encode()).hexdigest()

    def frozen_digest(self) -> str:
        return hashlib.sha256(self.foundation.encode()).hexdigest()


def generate(
    script: Mapping[str, Mapping[str, str]],
    slots: Sequence[Slot],
    output: Path,
    *,
    seed: int,
    budget: int,
    arm: str,
) -> None:
    """Write the scripted reply of ``arm`` for every slot, in the native record format."""
    rows = []
    for slot in slots:
        text = script[slot.key][arm]
        tokens = len(text) + 1
        rows.append(
            {
                "key": slot.key,
                "position": slot.position,
                "seed": slot_seed(seed, slot.position),
                "prompt_sha256": hashlib.sha256(slot.prompt.encode()).hexdigest(),
                "finish": "eos" if tokens <= budget else "length",
                "tokens": min(tokens, budget),
                "text": text[:budget],
            }
        )
    output.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def load_script(directory: Path) -> Any:
    return json.loads((directory / "script.json").read_bytes())
