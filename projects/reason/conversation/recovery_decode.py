"""Slot-based sampling for RES-960 on one T4.

Ordinary batched generation copies the whole key/value cache and expands it to every query head on
each step, and holds a batch until its longest reply ends. Here a preallocated cache is read in
place and a finished slot takes the next prompt. Weights, prompts and sampling rule are unchanged.
"""

from __future__ import annotations

import gc
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib import import_module
from typing import Any


@dataclass
class Request:
    key: Any
    tokens: list[int]
    limit: int
    seed: int
    reply: list[int] = field(default_factory=list)
    uniforms: Any = None
    length: int = 0


class SlotCache:
    """One preallocated key/value buffer. A slot holds an unpadded sequence from position 0."""

    def __init__(self, layers: int, slots: int, capacity: int) -> None:
        self.shape = (slots, capacity)
        self.keys: list[Any] = [None] * layers
        self.values: list[Any] = [None] * layers
        self.prefill: int | None = None
        self.active = 0
        self.width = 0
        self.positions: Any = None

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.width

    def update(self, key: Any, value: Any, layer: int, kwargs: Any = None) -> tuple[Any, Any]:
        if self.keys[layer] is None:
            slots, capacity = self.shape
            size = (slots, key.shape[1], capacity, key.shape[3])
            # Zeros, because a masked non-finite value would still poison the attention sum.
            self.keys[layer] = key.new_zeros(size)
            self.values[layer] = value.new_zeros(size)
        keys, values = self.keys[layer], self.values[layer]
        if self.prefill is not None:
            keys[self.prefill, :, : key.shape[2]] = key[0]
            values[self.prefill, :, : key.shape[2]] = value[0]
            return key, value
        rows = import_module("torch").arange(self.active, device=key.device)
        keys[rows, :, self.positions] = key[:, :, 0]
        values[rows, :, self.positions] = value[:, :, 0]
        return keys[: self.active, :, : self.width], values[: self.active, :, : self.width]

    def move(self, source: int, target: int, length: int) -> None:
        for buffer in (*self.keys, *self.values):
            buffer[target, :, :length] = buffer[source, :, :length]


@contextmanager
def grouped_attention() -> Iterator[None]:
    """Query heads that share a key head attend as extra queries, so no key is copied."""
    functional = import_module("torch").nn.functional
    registry = import_module("transformers.modeling_utils").ALL_ATTENTION_FUNCTIONS
    original = registry["sdpa"]

    def attention(
        module: Any, query: Any, key: Any, value: Any, mask: Any, scaling: Any = None, **kwargs: Any
    ) -> tuple[Any, None]:
        if query.shape[2] != 1 or mask is None:
            result: tuple[Any, None] = original(
                module, query, key, value, mask, scaling=scaling, **kwargs
            )
            return result
        rows, heads, _, size = query.shape
        shared = query.reshape(rows, key.shape[1], heads // key.shape[1], size)
        output = functional.scaled_dot_product_attention(
            shared, key, value, attn_mask=mask, scale=scaling
        )
        return output.reshape(rows, 1, heads, size), None

    registry["sdpa"] = attention
    try:
        yield
    finally:
        del registry["sdpa"]


def choose(logits: Any, uniforms: Any, temperature: float, top_p: float, top_k: int) -> Any:
    """Temperature, then top-k, then top-p, by inversion of one registered uniform per token."""
    torch = import_module("torch")
    scores, tokens = (logits.float() / temperature).topk(top_k, dim=-1)
    weights = scores.softmax(-1)
    # Keep the smallest leading set that reaches top_p.
    weights = weights * (weights.cumsum(-1) - weights < top_p)
    cumulative = weights.cumsum(-1)
    pick = (cumulative <= uniforms[:, None] * cumulative[:, -1:]).sum(-1, keepdim=True)
    last = (weights > 0).sum(-1, keepdim=True) - 1
    return tokens.gather(-1, torch.minimum(pick, last))[:, 0]


def run(
    model: Any,
    requests: list[Request],
    *,
    slots: int,
    capacity: int,
    stop_ids: tuple[int, ...],
    sampling: dict[str, Any],
    finished: Callable[[Request], Request | None],
    label: str,
) -> int:
    """Decode every request. ``finished`` may return a follow-up, which is served next."""
    torch = import_module("torch")
    sampling = {key: value for key, value in sampling.items() if key != "do_sample"}
    queue = deque(requests)
    active: list[Request] = []
    slots = min(slots, len(requests))
    # The buffer takes most of the free memory, so return an earlier job's blocks first.
    gc.collect()
    torch.cuda.empty_cache()
    cache = SlotCache(model.config.num_hidden_layers, slots, capacity)
    began = reported = time.monotonic()
    steps = done = 0

    def accept(request: Request, token: int) -> bool:
        """Record one token. Return whether the request ended."""
        nonlocal done
        request.reply.append(token)
        if token not in stop_ids and len(request.reply) < request.limit:
            return False
        follow_up = finished(request)
        if follow_up is not None:
            queue.appendleft(follow_up)
        done += 1
        return True

    def admit(slot: int) -> Request | None:
        """Fill a slot from the queue. A request can already end on its first token."""
        while queue:
            request = queue.popleft()
            request.length = len(request.tokens)
            if request.length + request.limit > capacity:
                raise ValueError("request exceeds the preallocated cache")
            generator = torch.Generator().manual_seed(request.seed)
            request.uniforms = torch.rand(request.limit, generator=generator).to(model.device)
            cache.prefill, cache.width = slot, 0
            ids = torch.tensor([request.tokens], device=model.device)
            logits = model(
                input_ids=ids,
                attention_mask={"full_attention": None},
                position_ids=torch.arange(request.length, device=model.device)[None],
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            ).logits[:, -1]
            cache.prefill = None
            token = int(choose(logits, request.uniforms[:1], **sampling))
            if not accept(request, token):
                return request
        return None

    with torch.inference_mode(), grouped_attention():
        while queue or active:
            while queue and len(active) < slots:
                request = admit(len(active))
                if request is not None:
                    active.append(request)
            if not active:
                break
            positions = torch.tensor([r.length for r in active], device=model.device)
            cache.active, cache.positions = len(active), positions
            cache.width = max(r.length for r in active) + 1
            seen = torch.arange(cache.width, device=model.device)[None] <= positions[:, None]
            logits = model(
                input_ids=torch.tensor([[r.reply[-1]] for r in active], device=model.device),
                attention_mask={"full_attention": seen[:, None, None]},
                position_ids=positions[:, None],
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            ).logits[:, -1]
            uniforms = torch.stack([r.uniforms[len(r.reply)] for r in active])
            tokens = choose(logits, uniforms, **sampling).tolist()
            steps += 1
            for request in active:
                request.length += 1
            # Highest slot first, so the slot moved into a gap is always still active.
            for slot in range(len(active) - 1, -1, -1):
                if not accept(active[slot], tokens[slot]):
                    continue
                replacement = admit(slot)
                if replacement is not None:
                    active[slot] = replacement
                    continue
                last = active.pop()
                if slot < len(active):
                    cache.move(len(active), slot, last.length)
                    active[slot] = last
            if time.monotonic() - reported >= 60:
                reported = time.monotonic()
                print(
                    f"{label}: progress {done} ended, {len(active)} active, {len(queue)} queued, "
                    f"{steps} steps, {steps / (reported - began):.2f} steps/s",
                    flush=True,
                )
    return steps
