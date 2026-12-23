"""Native RES-960 worker. Receives only prompts or the admitted TRAIN export."""

from __future__ import annotations

import hashlib
import json
import time
from importlib import import_module
from pathlib import Path
from typing import Any

from projects.reason.conversation import worker

STOP_IDS = (151645, 151643)
RESERVE = 384
TRAIN_LIMIT = 4608
BUDGETS = (2048, 4096)
SEEDS = (960, 961)
# T4 decoding costs about the same per step at any batch that fits, so 2 could not finish in time.
BATCH = 16
# A continuation reads up to 4,000 tokens per row at once, which 16 rows cannot fit.
FINAL_BATCH = 8
TRAIN_SEED = 960
PROMPT_LIMIT = 512
CLOSING_REQUEST = (
    "Finish your answer now. State the requested result, units where applicable, and the "
    "scientifically supported conclusion. If information is missing, say what is missing."
)
_TOKENIZER_FILES = {
    "config.json": "5beea1a4a34c62782bfb2f911c606741a3bab8f92d80a118fa053c28af12e8ba",
    "generation_config.json": "835fffe355c9438e7a25be099b3fccaa98350b83451f9fd2d99512e74f1ade48",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3",
}


def tokenizer_audit(path: Path) -> Any:
    for name, expected in _TOKENIZER_FILES.items():
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"pinned tokenizer asset differs: {name}")
    native = json.loads((path / "generation_config.json").read_bytes())
    if tuple(native["eos_token_id"]) != STOP_IDS or native["pad_token_id"] != STOP_IDS[1]:
        raise ValueError("native termination configuration differs")
    tokenizer = worker._tokenizer(str(path))
    if (tokenizer.eos_token_id, tokenizer.pad_token_id) != STOP_IDS:
        raise ValueError("chat and padding tokens differ")
    return tokenizer


def termination(tokens: list[int], limit: int) -> tuple[list[int], str, int]:
    if not 0 < len(tokens) <= limit:
        raise ValueError("completion token count is outside the dispatched limit")
    for index, token in enumerate(tokens):
        if token in STOP_IDS:
            if any(value != STOP_IDS[1] for value in tokens[index + 1 :]):
                raise ValueError("received non-padding tokens after native stop")
            return tokens[:index], "chat_end" if token == STOP_IDS[0] else "end_of_text", index + 1
    if len(tokens) != limit:
        raise ValueError("short completion has no registered stop token")
    return tokens, "limit", len(tokens)


def _content(tokenizer: Any, text: str) -> None:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty prompt or training target")
    if set(tokenizer.encode(text, add_special_tokens=False)) & set(tokenizer.all_special_ids):
        raise ValueError("message contains a native control token")


def audit_targets(tokenizer: Any, rows: list[dict[str, Any]]) -> dict[str, int]:
    """Tokenize full native chats before TRL. Live trainer tensors are checked again."""
    total = max_row = 0
    if not rows:
        raise ValueError("empty TRAIN export")
    for row in rows:
        user, assistant = row["messages"]
        if (user["role"], assistant["role"]) != ("user", "assistant"):
            raise ValueError("expected one prompt and one worked answer")
        for message in (user, assistant):
            _content(tokenizer, message["content"])
        prefix = tokenizer.apply_chat_template([user], tokenize=True, add_generation_prompt=True)
        full = tokenizer.apply_chat_template([user, assistant], tokenize=True)
        if (
            len(full) > TRAIN_LIMIT
            or len(prefix) > PROMPT_LIMIT
            or full[: len(prefix)] != prefix
            or full[len(prefix) :].count(STOP_IDS[0]) != 1
            or tokenizer.decode(full[len(prefix) :]).rstrip("\n")
            != assistant["content"] + tokenizer.eos_token
        ):
            raise ValueError("full target, boundary or EOS would not survive training")
        total += len(full) - len(prefix)
        max_row = max(max_row, len(full))
    return {"rows": len(rows), "tokens": total, "max_row": max_row}


def _decode(
    tokenizer: Any, model: Any, rows: list[list[dict[str, str]]], limit: int, seed: int
) -> tuple[list[tuple[str, str, int]], float]:
    torch = import_module("torch")
    texts = [
        tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        for messages in rows
    ]
    inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    inputs = inputs.to(model.device)
    start = time.monotonic()
    torch.manual_seed(seed)
    model.config.use_cache = True
    with torch.inference_mode():
        result = model.generate(
            **inputs,
            **worker.SAMPLING,
            max_new_tokens=limit,
            eos_token_id=list(STOP_IDS),
            pad_token_id=STOP_IDS[1],
        )
    elapsed = time.monotonic() - start
    results = []
    for sequence in result[:, inputs["input_ids"].shape[1] :]:
        tokens, stop, count = termination(sequence.tolist(), limit)
        results.append((tokenizer.decode(tokens, skip_special_tokens=True), stop, count))
    if len(results) != len(rows):
        raise ValueError("generation did not match the dispatched batch")
    return results, elapsed


def generate(
    tokenizer: Any,
    model: Any,
    rows: list[dict[str, Any]],
    output: Path,
    *,
    label: str,
    budget: int,
    seed: int,
    order: list[str],
) -> None:
    """Use a shared, bounded continuation only when ordinary native delivery reaches its cap.

    ``order`` is the whole registered cohort. A resumed job sends only its missing rows, which
    keep the batch and seed of their registered position. Rows of a batch are written together.
    """
    by_id = {row["id"]: row for row in rows}
    if budget not in BUDGETS or seed not in SEEDS or len(by_id) != len(rows):
        raise ValueError("unregistered budget, seed or duplicated prompt")
    if len(set(order)) != len(order) or not set(by_id) <= set(order):
        raise ValueError("prompt rows are outside the registered order")
    for row in rows:
        if set(row) != {"id", "messages"} or [m["role"] for m in row["messages"]] != ["user"]:
            raise ValueError("generation accepts only registered prompt rows")
        _content(tokenizer, row["messages"][0]["content"])
        if (
            len(
                tokenizer.apply_chat_template(
                    row["messages"],
                    tokenize=True,
                    add_generation_prompt=True,
                )
            )
            > PROMPT_LIMIT
        ):
            raise ValueError("prompt exceeds the registered cap")
    with output.open("x", encoding="utf-8") as stream:
        for start in range(0, len(order), BATCH):
            batch = [by_id[key] for key in order[start : start + BATCH] if key in by_id]
            if not batch:
                continue
            decoded, elapsed = _decode(
                tokenizer, model, [r["messages"] for r in batch], budget - RESERVE, seed + start
            )
            capped = [index for index, (_, stop, _) in enumerate(decoded) if stop == "limit"]
            finals: dict[int, tuple[str, str, int]] = {}
            final_elapsed = 0.0
            for group in range(0, len(capped), FINAL_BATCH):
                members = capped[group : group + FINAL_BATCH]
                delivered, seconds = _decode(
                    tokenizer,
                    model,
                    [
                        [
                            *batch[index]["messages"],
                            {"role": "assistant", "content": decoded[index][0]},
                            {"role": "user", "content": CLOSING_REQUEST},
                        ]
                        for index in members
                    ],
                    RESERVE,
                    seed + start + group + 1000,
                )
                finals.update(zip(members, delivered, strict=True))
                final_elapsed += seconds
            lines = []
            for index, (row, (work, work_stop, work_tokens)) in enumerate(
                zip(batch, decoded, strict=True)
            ):
                final, final_stop, final_tokens = finals.get(index, ("", None, 0))
                complete = (
                    bool(final.strip()) and final_stop != "limit"
                    if final_stop is not None
                    else bool(work.strip()) and work_stop != "limit"
                )
                report = {
                    "id": row["id"],
                    "label": label,
                    "seed": seed,
                    "budget": budget,
                    "batch": start // BATCH,
                    "prompt_sha256": hashlib.sha256(
                        row["messages"][0]["content"].encode()
                    ).hexdigest(),
                    "text": work + ("\n\n" + final if final else ""),
                    "complete": complete,
                    "work_stop": work_stop,
                    "final_stop": final_stop,
                    "work_tokens": work_tokens,
                    "final_tokens": final_tokens,
                    "batch_seconds": round(elapsed, 3),
                    "final_batch_seconds": round(final_elapsed, 3),
                }
                lines.append(json.dumps(report, ensure_ascii=False) + "\n")
            stream.write("".join(lines))
            stream.flush()
            print(f"{label}: batch {start // BATCH} {len(batch)} rows {elapsed:.0f}s", flush=True)


def train(tokenizer: Any, model: Any, rows: list[dict[str, Any]], output: Path) -> dict[str, Any]:
    audit_targets(tokenizer, rows)
    if output.exists() or getattr(model, "peft_config", None):
        raise ValueError("TRAIN requires a fresh foundation and a new checkpoint path")
    return worker.train(
        tokenizer,
        model,
        rows,
        output,
        epochs=1,
        batch_size=1,
        learning_rate=5e-5,
        max_train_tokens=TRAIN_LIMIT,
        seed=TRAIN_SEED,
    )
