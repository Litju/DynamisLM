"""Native RES-960 worker. Receives only prompts or the admitted TRAIN export."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from projects.reason.conversation import worker
from projects.reason.conversation.recovery_decode import Request, run

STOP_IDS = (151645, 151643)
RESERVE = 384
TRAIN_LIMIT = 4608
BUDGETS = (2048, 4096)
SEEDS = (960, 961)
# Concurrent slots. A T4 step has a large fixed cost, so 2 could not finish in time.
BATCH = 16
CLOSING_ROOM = 256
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


def _row_seed(seed: int, position: int, closing: bool) -> int:
    """One stream per registered row, so arms share it and a resumed row keeps it."""
    return (seed * 1_000 + position) * 2 + closing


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
    keep the random stream of their registered position. Each reply is written when it ends.
    """
    by_id = {row["id"]: row for row in rows}
    if budget not in BUDGETS or seed not in SEEDS or len(by_id) != len(rows) or not rows:
        raise ValueError("unregistered budget, seed, empty job or duplicated prompt")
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

    def encode(messages: list[dict[str, str]]) -> list[int]:
        return list(
            tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        )

    work: dict[str, tuple[str, str, int]] = {}
    started, began = time.time(), time.monotonic()
    with output.open("x", encoding="utf-8") as stream:

        def finished(request: Request) -> Request | None:
            """Deliver a reply, or ask once for the conclusion if its working was capped."""
            position, closing = request.key
            key = order[position]
            tokens, stop, count = termination(request.reply, request.limit)
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            messages = by_id[key]["messages"]
            if not closing:
                work[key] = (text, stop, count)
                if stop == "limit":
                    closing_messages = [
                        *messages,
                        {"role": "assistant", "content": text},
                        {"role": "user", "content": CLOSING_REQUEST},
                    ]
                    return Request(
                        (position, True),
                        encode(closing_messages),
                        RESERVE,
                        _row_seed(seed, position, True),
                    )
            working, work_stop, work_tokens = work[key]
            final, final_stop, final_tokens = (text, stop, count) if closing else ("", None, 0)
            complete = (
                bool(final.strip()) and final_stop != "limit"
                if closing
                else bool(working.strip()) and work_stop != "limit"
            )
            report = {
                "id": key,
                "label": label,
                "seed": seed,
                "budget": budget,
                "position": position,
                "prompt_sha256": hashlib.sha256(messages[0]["content"].encode()).hexdigest(),
                "text": working + ("\n\n" + final if final else ""),
                "complete": complete,
                "work_stop": work_stop,
                "final_stop": final_stop,
                "work_tokens": work_tokens,
                "final_tokens": final_tokens,
                "job_started": round(started, 3),
                "job_seconds": round(time.monotonic() - began, 3),
            }
            stream.write(json.dumps(report, ensure_ascii=False) + "\n")
            stream.flush()
            return None

        requests = [
            Request(
                (position, False),
                encode(by_id[key]["messages"]),
                budget - RESERVE,
                _row_seed(seed, position, False),
            )
            for position, key in enumerate(order)
            if key in by_id
        ]
        steps = run(
            model,
            requests,
            slots=BATCH,
            # Room for the prompt, the whole budget and the closing turn.
            capacity=max(len(r.tokens) for r in requests) + budget + CLOSING_ROOM,
            stop_ids=STOP_IDS,
            sampling=worker.SAMPLING,
            finished=finished,
            label=label,
        )
    print(
        f"{label}: job {len(rows)} rows {steps} steps {time.monotonic() - began:.0f}s", flush=True
    )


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
