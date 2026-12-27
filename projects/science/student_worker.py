"""Training and generation mechanics for the next Science student (RES-1048 F-06).

It replaces nothing: ``projects/reason/conversation/worker.py`` keeps the exact bytes that sealed
Reason and Science runs replay. Four confirmed defects of that trainer are fixed here.

* An update that overflows is retried on the same rows at a lower loss scale. The old trainer
  dropped the rows of a skipped step and counted the step as done.
* Gradients accumulate over a registered group of rows, normalised by the supervised tokens of
  the whole group, so a short last group is not under-weighted.
* The learning-rate schedule counts applied updates only.
* Every reply has its own registered random stream and both native stop tokens, so batch size and
  order do not decide what a prompt receives.

Rank, accumulation, learning rate and epochs are experimental choices. Nothing here shows that a
particular value improves learning. The update loop is plain Python and does not import torch, so
the accounting is tested in ordinary CI; ``TorchEngine`` supplies the tensors.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol

STOP_IDS = (151645, 151643)
IGNORE = -100
SEED_STRIDE = 1_000


class TrainingError(RuntimeError):
    """A registered training invariant failed. The adapter must not be used."""


@dataclass(frozen=True, slots=True)
class Recipe:
    rank: int
    alpha: int
    dropout: float
    epochs: int
    accumulation: int
    learning_rate: float
    warmup_updates: int
    weight_decay: float
    max_grad_norm: float
    seed: int
    max_tokens: int
    # 1.0 disables loss scaling, for full-precision training.
    initial_scale: float = 1.0
    max_retries: int = 12

    def __post_init__(self) -> None:
        if (
            min(self.rank, self.alpha, self.epochs, self.accumulation, self.max_tokens) < 1
            or self.learning_rate <= 0
            or not 0 <= self.dropout < 1
            or min(self.warmup_updates, self.weight_decay, self.max_retries) < 0
            or self.max_grad_norm <= 0
            or self.initial_scale < 1
        ):
            raise ValueError("the recipe is outside its valid range")


@dataclass(frozen=True, slots=True)
class Example:
    id: str
    tokens: tuple[int, ...]
    # IGNORE for the prompt, the token itself for each supervised position.
    labels: tuple[int, ...]

    @property
    def supervised(self) -> int:
        return sum(label != IGNORE for label in self.labels)


def encode(tokenizer: Any, row: Mapping[str, Any], limit: int) -> Example:
    """Native chat tokens with loss on the reply and its end token, and on nothing else."""
    messages = list(row["messages"])
    if [m["role"] for m in messages] != ["user", "assistant"]:
        raise TrainingError(f"{row['id']}: expected one prompt and one reply")
    specials = set(tokenizer.all_special_ids)
    for message in messages:
        if not message["content"].strip() or specials & set(
            tokenizer.encode(message["content"], add_special_tokens=False)
        ):
            raise TrainingError(f"{row['id']}: empty text or a control token in the text")
    prompt = list(
        tokenizer.apply_chat_template(messages[:1], tokenize=True, add_generation_prompt=True)
    )
    whole = list(tokenizer.apply_chat_template(messages, tokenize=True))
    if whole[: len(prompt)] != prompt:
        raise TrainingError(f"{row['id']}: the training prompt differs from the inference prompt")
    target = whole[len(prompt) :]
    if target.count(STOP_IDS[0]) != 1:
        raise TrainingError(f"{row['id']}: the reply needs exactly one end token")
    # The template writes a newline after the end token. Inference stops before it.
    target = target[: target.index(STOP_IDS[0]) + 1]
    if tokenizer.decode(target[:-1]) != messages[1]["content"]:
        raise TrainingError(f"{row['id']}: the reply does not survive tokenization")
    tokens = prompt + target
    if len(tokens) > limit:
        raise TrainingError(f"{row['id']}: {len(tokens)} tokens exceed {limit}; never truncate")
    return Example(str(row["id"]), tuple(tokens), (*[IGNORE] * len(prompt), *target))


def schedule(count: int, recipe: Recipe) -> list[tuple[int, tuple[int, ...]]]:
    """The registered order: (epoch, row positions) for each update. Each epoch uses every row."""
    if count < 1:
        raise ValueError("no training rows")
    updates = []
    for epoch in range(recipe.epochs):
        order = list(range(count))
        random.Random(recipe.seed * SEED_STRIDE + epoch).shuffle(order)
        updates += [
            (epoch, tuple(order[i : i + recipe.accumulation]))
            for i in range(0, count, recipe.accumulation)
        ]
    return updates


def learning_rate(update: int, total: int, recipe: Recipe) -> float:
    """Linear warm-up, then cosine decay. ``update`` counts applied updates from zero."""
    if update < recipe.warmup_updates:
        return recipe.learning_rate * (update + 1) / recipe.warmup_updates
    progress = (update - recipe.warmup_updates) / max(1, total - recipe.warmup_updates)
    return recipe.learning_rate * 0.5 * (1 + math.cos(math.pi * progress))


class Engine(Protocol):
    def begin(self, seed: int) -> None:
        """Clear gradients and restart the dropout stream of this update."""

    def backward(self, example: Example, denominator: int, scale: float) -> float:
        """Accumulate the gradient of scale * summed loss / denominator. Return the summed loss."""

    def gradient_norm(self, scale: float) -> float:
        """Remove the scale from the gradients and return their norm, finite or not."""

    def step(self, rate: float, clip: float) -> None:
        """Multiply the gradients by ``clip`` and apply one optimizer update."""

    def digest(self) -> str:
        """Identity of the trainable weights."""

    def frozen_digest(self) -> str:
        """Identity of everything that must not change."""


def fit(
    engine: Engine,
    examples: Sequence[Example],
    recipe: Recipe,
    *,
    receipts: Sequence[Mapping[str, Any]] = (),
    on_update: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Apply every planned update exactly once, or raise.

    ``receipts`` are those of an interrupted run whose engine state was restored after their last
    update. The remaining updates are the ones an uninterrupted run would have made.
    """
    if len({e.id for e in examples}) != len(examples) or any(not e.supervised for e in examples):
        raise ValueError("rows need distinct ids and a supervised reply")
    plan = schedule(len(examples), recipe)
    done: list[dict[str, Any]] = [dict(r) for r in receipts]
    expected = [list(examples[i].id for i in rows) for _, rows in plan]
    if [r["rows"] for r in done] != expected[: len(done)]:
        raise TrainingError("the retained receipts belong to another schedule")
    if done and done[-1]["weights"] != engine.digest():
        raise TrainingError("the restored adapter is not the one the last receipt names")
    frozen = engine.frozen_digest()
    scale = done[-1]["next_scale"] if done else recipe.initial_scale
    for number in range(len(done), len(plan)):
        epoch, rows = plan[number]
        group = [examples[i] for i in rows]
        tokens = sum(e.supervised for e in group)
        retries = 0
        while True:
            # The same seed on every retry: dropout masks do not depend on an overflow.
            engine.begin(recipe.seed * 1_000_003 + number)
            loss = math.fsum(engine.backward(e, tokens, scale) for e in group) / tokens
            norm = engine.gradient_norm(scale)
            if math.isfinite(loss) and math.isfinite(norm):
                break
            if not math.isfinite(loss) or scale <= 1.0 or retries >= recipe.max_retries:
                raise TrainingError(
                    f"update {number}: loss {loss}, gradient norm {norm} at scale {scale}"
                )
            scale, retries = max(1.0, scale / 2), retries + 1
        if norm == 0:
            raise TrainingError(f"update {number}: the gradient is exactly zero")
        rate = learning_rate(number, len(plan), recipe)
        engine.step(rate, min(1.0, recipe.max_grad_norm / norm))
        receipt = {
            "update": number,
            "epoch": epoch,
            "rows": [e.id for e in group],
            "supervised_tokens": tokens,
            "loss": loss,
            "gradient_norm": norm,
            "learning_rate": rate,
            "scale": scale,
            "overflow_retries": retries,
            "next_scale": scale,
            "weights": engine.digest(),
        }
        done.append(receipt)
        if on_update is not None:
            on_update(receipt)
    return audit(done, examples, recipe, frozen, engine.frozen_digest())


def audit(
    receipts: Sequence[Mapping[str, Any]],
    examples: Sequence[Example],
    recipe: Recipe,
    frozen_before: str,
    frozen_after: str,
) -> dict[str, Any]:
    """Prove from the receipts that the registered run happened, with no skipped update."""
    plan = schedule(len(examples), recipe)
    if [r["update"] for r in receipts] != list(range(len(plan))):
        raise TrainingError("applied updates differ from the plan")
    seen: dict[str, int] = {}
    for receipt in receipts:
        for row in receipt["rows"]:
            seen[row] = seen.get(row, 0) + 1
    if seen != {e.id: recipe.epochs for e in examples}:
        raise TrainingError("a row was not used exactly once per epoch")
    weights = [r["weights"] for r in receipts]
    if len(set(weights)) != len(weights):
        raise TrainingError("an update left the adapter unchanged")
    if frozen_before != frozen_after:
        raise TrainingError("training changed the frozen foundation")
    per_epoch = [r for r in receipts if r["epoch"] == recipe.epochs - 1]
    return {
        "recipe": asdict(recipe),
        "planned_updates": len(plan),
        "applied_updates": len(receipts),
        "skipped_updates": 0,
        "overflow_retries": sum(r["overflow_retries"] for r in receipts),
        "rows": len(examples),
        "supervised_tokens_per_epoch": sum(e.supervised for e in examples),
        # Diagnostic only. A falling loss says nothing about scientific correctness.
        "final_epoch_loss": math.fsum(r["loss"] * r["supervised_tokens"] for r in per_epoch)
        / sum(r["supervised_tokens"] for r in per_epoch),
        "adapter_sha256": weights[-1],
        "foundation_unchanged": True,
    }


# ------------------------------------------------------------------ torch


class TorchEngine:
    """One causal language model whose trainable parameters are the adapter."""

    def __init__(self, model: Any, recipe: Recipe) -> None:
        self.torch = import_module("torch")
        self.model = model.train()
        self.trainable = [(n, p) for n, p in sorted(model.named_parameters()) if p.requires_grad]
        if not self.trainable or any("lora_" not in name for name, _ in self.trainable):
            raise TrainingError("only adapter parameters may train")
        if any(p.dtype != self.torch.float32 for _, p in self.trainable):
            # Half-precision master weights lose small updates and cannot be unscaled safely.
            raise TrainingError("keep the adapter in float32")
        self.optimizer = self.torch.optim.AdamW(
            [p for _, p in self.trainable],
            lr=recipe.learning_rate,
            weight_decay=recipe.weight_decay,
        )

    def begin(self, seed: int) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        self.torch.manual_seed(seed)

    def backward(self, example: Example, denominator: int, scale: float) -> float:
        torch = self.torch
        device = self.trainable[0][1].device
        ids = torch.tensor([example.tokens], device=device)
        # Position t predicts token t + 1.
        # The reply is the end of the row, so only its scores are computed. A long prompt would
        # otherwise need gigabytes for scores that carry no loss.
        kept = example.supervised + 1
        labels = torch.tensor(example.labels[1 - kept :], device=device)
        output = self.model(input_ids=ids, use_cache=False, logits_to_keep=kept)
        logits = output.logits[0, :-1].float()
        loss = torch.nn.functional.cross_entropy(
            logits, labels, ignore_index=IGNORE, reduction="sum"
        )
        (loss * (scale / denominator)).backward()
        return float(loss.detach())

    def gradient_norm(self, scale: float) -> float:
        grads = [p.grad for _, p in self.trainable if p.grad is not None]
        if not grads:
            return 0.0
        for grad in grads:
            grad.div_(scale)
        return float(self.torch.linalg.vector_norm(self.torch.stack([g.norm() for g in grads])))

    def step(self, rate: float, clip: float) -> None:
        for _, parameter in self.trainable:
            if parameter.grad is not None:
                parameter.grad.mul_(clip)
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        self.optimizer.step()

    def _digest(self, parameters: Sequence[tuple[str, Any]]) -> str:
        digest = hashlib.sha256()
        for name, value in parameters:
            raw = value.detach().cpu().contiguous()
            digest.update(name.encode() + raw.view(self.torch.uint8).numpy().tobytes())
        return digest.hexdigest()

    def digest(self) -> str:
        return self._digest(self.trainable)

    def frozen_digest(self) -> str:
        """All frozen tensors, not a sample: a sample can miss the one that changed."""
        return self._digest(
            [(n, p) for n, p in sorted(self.model.named_parameters()) if not p.requires_grad]
        )

    def save(self, path: Path) -> None:
        """Everything a resumed run needs, written atomically."""
        pending = path.with_name(f".{path.name}.pending")
        self.torch.save(
            {
                "adapter": {n: p.detach().cpu() for n, p in self.trainable},
                "optimizer": self.optimizer.state_dict(),
            },
            pending,
        )
        pending.replace(path)

    def adapter_bytes(self) -> bytes:
        """The adapter alone. Optimizer state is twice its size and serves only a resumed run."""
        buffer = io.BytesIO()
        self.torch.save({n: p.detach().cpu().clone() for n, p in self.trainable}, buffer)
        return buffer.getvalue()

    def restore(self, path: Path) -> None:
        state = self.torch.load(path, map_location="cpu", weights_only=True)
        if set(state["adapter"]) != {n for n, _ in self.trainable}:
            raise TrainingError("the checkpoint belongs to another adapter")
        with self.torch.no_grad():
            for name, parameter in self.trainable:
                parameter.copy_(state["adapter"][name])
        self.optimizer.load_state_dict(state["optimizer"])


# The size that earlier campaigns moved over the Colab CLI without a timeout.
PART_BYTES = 16 * 1024 * 1024


def write_parts(output: Path, raw: bytes, size: int = PART_BYTES) -> list[str]:
    """Split the adapter, so that no transfer depends on one large request."""
    names = []
    for number, start in enumerate(range(0, len(raw), size)):
        name = f"adapter.part{number:03d}"
        (output / name).write_bytes(raw[start : start + size])
        names.append(name)
    manifest = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "parts": names}
    (output / "adapter.json").write_text(json.dumps(manifest))
    return ["adapter.json", *names]


def join_parts(manifest: bytes, read: Callable[[str], bytes]) -> bytes:
    expected = json.loads(manifest)
    raw = b"".join(read(name) for name in expected["parts"])
    if not raw or hashlib.sha256(raw).hexdigest() != expected["sha256"]:
        raise TrainingError("the adapter parts do not form the exported adapter")
    return raw


def load_adapter(model: Any, raw: bytes) -> None:
    """Write exported weights into the adapter of ``model``. Every tensor must be present."""
    torch = import_module("torch")
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    target = {n: p for n, p in model.named_parameters() if "lora_" in n}
    if set(state) != set(target) or any(state[n].shape != p.shape for n, p in target.items()):
        raise TrainingError("the exported weights belong to another adapter")
    with torch.no_grad():
        for name, parameter in target.items():
            parameter.copy_(state[name])


# ------------------------------------------------------------------ generation


@dataclass(frozen=True, slots=True)
class Slot:
    """One registered reply. Arms share ``position``, so paired replies share a random stream."""

    key: str
    position: int
    prompt: str


# The stage ended before this reply did. Nothing is known about it.
UNFINISHED = "unfinished"


class _DeadlineError(Exception):
    """Raised between two replies to leave the decoder at the deadline."""


def slot_seed(seed: int, position: int) -> int:
    return seed * SEED_STRIDE + position


def check_generation_config(raw: bytes) -> None:
    """Both native stop tokens must come from the pinned foundation, not from the tokenizer."""
    config = json.loads(raw)
    if tuple(config["eos_token_id"]) != STOP_IDS or config["pad_token_id"] != STOP_IDS[1]:
        raise ValueError("the foundation's native stop tokens differ from the registered ones")


def finish(tokens: Sequence[int], limit: int) -> tuple[list[int], str]:
    """The visible tokens and how the reply ended. Reaching the limit is not a finished reply."""
    for index, token in enumerate(tokens):
        if token in STOP_IDS:
            if index != len(tokens) - 1:
                raise ValueError("tokens follow a native stop")
            return list(tokens[:index]), "eos"
    if len(tokens) != limit:
        raise ValueError("a reply ended without a stop token and below its limit")
    return list(tokens), "length"


def generate(
    tokenizer: Any,
    model: Any,
    slots: Sequence[Slot],
    output: Path,
    *,
    seed: int,
    budget: int,
    sampling: Mapping[str, Any],
    concurrency: int,
    long_prompts: int = 0,
    long_concurrency: int = 0,
    until: float = math.inf,
) -> None:
    """Write one record per slot as soon as it ends, through the decoder B1 used.

    Prompts of ``long_prompts`` tokens or more run last and with their own concurrency, because
    every slot reserves memory for the longest prompt of its job. Each slot keeps its own position
    and random stream. After ``until`` (monotonic) the remaining slots are recorded as unfinished.
    """
    decode = import_module("projects.reason.conversation.recovery_decode")
    if len({s.key for s in slots}) != len(slots) or len({s.position for s in slots}) != len(slots):
        raise ValueError("slots need distinct keys and positions")
    by_position = {s.position: s for s in slots}
    requests = []
    for slot in sorted(slots, key=lambda s: s.position):
        prompt = [{"role": "user", "content": slot.prompt}]
        tokens = list(
            tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
        )
        requests.append(
            decode.Request(slot.position, tokens, budget, slot_seed(seed, slot.position))
        )
    model.eval()
    jobs = [(requests, concurrency)]
    if long_prompts:
        jobs = [
            ([r for r in requests if len(r.tokens) < long_prompts], concurrency),
            ([r for r in requests if len(r.tokens) >= long_prompts], long_concurrency),
        ]
    written: set[int] = set()
    with output.open("x", encoding="utf-8") as stream:

        def ended(request: Any) -> None:
            written.add(request.key)
            slot = by_position[request.key]
            visible, reason = finish(request.reply, budget)
            record = {
                "key": slot.key,
                "position": slot.position,
                "seed": request.seed,
                "prompt_sha256": hashlib.sha256(slot.prompt.encode()).hexdigest(),
                "finish": reason,
                "tokens": len(request.reply),
                "text": tokenizer.decode(visible, skip_special_tokens=True),
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()

        def overdue(*_: Any) -> None:
            if time.monotonic() > until:
                raise _DeadlineError

        # Checked before every step: one very long reply may otherwise outlast the stage.
        hook = model.register_forward_pre_hook(overdue) if until < math.inf else None
        try:
            for job, slots_used in jobs:
                if job:
                    decode.run(
                        model,
                        job,
                        slots=slots_used,
                        capacity=max(len(r.tokens) for r in job) + budget,
                        stop_ids=STOP_IDS,
                        sampling=dict(sampling),
                        finished=ended,
                        label="student",
                    )
        except _DeadlineError:
            print(
                f"stopped at the deadline with {len(written)} of {len(slots)} replies", flush=True
            )
        finally:
            if hook is not None:
                hook.remove()
        for request in requests:
            if request.key not in written:
                slot = by_position[request.key]
                record = {
                    "key": slot.key,
                    "position": slot.position,
                    "seed": request.seed,
                    "prompt_sha256": hashlib.sha256(slot.prompt.encode()).hexdigest(),
                    "finish": UNFINISHED,
                    "tokens": 0,
                    "text": "",
                }
                stream.write(json.dumps(record) + "\n")


def read_replies(raw: bytes, slots: Sequence[Slot], *, seed: int) -> dict[str, dict[str, Any]]:
    """Every registered slot once, from the registered prompt and stream, or an error."""
    expected = {s.key: s for s in slots}
    replies: dict[str, dict[str, Any]] = {}
    for line in raw.splitlines(keepends=True):
        if not line.endswith(b"\n"):
            raise ValueError("the reply file ends in a torn line")
        row = json.loads(line)
        slot = expected.get(row.get("key"))
        if (
            slot is None
            or row["key"] in replies
            or row.get("position") != slot.position
            or row.get("seed") != slot_seed(seed, slot.position)
            or row.get("prompt_sha256") != hashlib.sha256(slot.prompt.encode()).hexdigest()
            or row.get("finish") not in ("eos", "length", UNFINISHED)
            or not isinstance(row.get("text"), str)
        ):
            raise ValueError(f"a reply differs from its registered slot: {row.get('key')}")
        replies[row["key"]] = row
    if missing := sorted(set(expected) - set(replies)):
        raise ValueError(f"missing replies: {missing[:5]} ({len(missing)} in total)")
    return replies
