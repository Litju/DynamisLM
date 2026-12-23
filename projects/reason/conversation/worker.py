"""Native Hugging Face generation and QLoRA SFT for conversational Reason.

This file runs alone on a GPU worker: it imports nothing from the repository. References never
reach it. ``generate`` reads prompt-only rows and ``train`` reads worked TRAIN rows.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import time
from importlib import import_module
from pathlib import Path
from typing import Any

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
SEED = 957
# The provider's generation_config at the pinned revision.
SAMPLING = {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20}
MAX_NEW_TOKENS = 2048
MAX_TRAIN_TOKENS = 1536


def read_rows(path: Path | str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def _tokenizer(source: str) -> Any:
    options = {"revision": REVISION} if source == MODEL else {}
    tokenizer = import_module("transformers").AutoTokenizer.from_pretrained(
        source, padding_side="left", **options
    )
    if tokenizer.eos_token != "<|im_end|>" or tokenizer.pad_token_id is None:
        raise ValueError("unexpected chat end or padding token")
    return tokenizer


def load(adapter: Path | str | None = None, source: str = MODEL) -> tuple[Any, Any]:
    """Load the pinned foundation in NF4 with FP16 compute, plus an optional saved adapter."""
    torch, transformers = import_module("torch"), import_module("transformers")

    options = {"revision": REVISION} if source == MODEL else {}
    model = transformers.AutoModelForCausalLM.from_pretrained(
        source,
        device_map={"": 0},
        dtype=torch.float16,
        attn_implementation="sdpa",
        quantization_config=transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=False,
        ),
        **options,
    )
    if adapter is not None:
        model = import_module("peft").PeftModel.from_pretrained(model, str(adapter))
    return _tokenizer(source), model.eval()


def generate(
    tokenizer: Any,
    model: Any,
    rows: list[dict[str, Any]],
    output: Path | str,
    label: str,
    *,
    batch_size: int = 8,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> list[dict[str, Any]]:
    """Sample one completion per prompt; every batch restarts the same registered seed."""
    torch = import_module("torch")

    if any([m["role"] for m in row["messages"]] != ["user"] for row in rows):
        raise ValueError("generation accepts prompt-only rows")
    results = []
    model.config.use_cache = True
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        texts = [
            tokenizer.apply_chat_template(
                row["messages"], tokenize=False, add_generation_prompt=True
            )
            for row in batch
        ]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        inputs = inputs.to(model.device)
        torch.manual_seed(SEED)
        began = time.monotonic()
        with torch.inference_mode():
            ids = model.generate(
                **inputs,
                **SAMPLING,
                max_new_tokens=max_new_tokens,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        seconds = time.monotonic() - began
        for row, sequence in zip(batch, ids[:, inputs["input_ids"].shape[1] :], strict=True):
            tokens = sequence.tolist()
            ended = tokenizer.eos_token_id in tokens
            if ended:
                tokens = tokens[: tokens.index(tokenizer.eos_token_id)]
            results.append(
                {
                    "id": row["id"],
                    "label": label,
                    "text": tokenizer.decode(tokens, skip_special_tokens=True),
                    "tokens": len(tokens),
                    "complete": ended,
                    "batch_seconds": round(seconds, 2),
                }
            )
        Path(output).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
        done = results[-len(batch) :]
        rate = sum(r["tokens"] for r in done) / seconds
        print(f"{label}: {len(results)}/{len(rows)} {seconds:.0f}s {rate:.0f} tok/s", flush=True)
    return results


def audit_supervision(tokenizer: Any, dataset: Any, rows: list[dict[str, Any]]) -> dict[str, int]:
    """Check the trainer's real tensors: only the assistant reply and its end token are targets."""
    supervised = longest = 0
    for row, encoded in zip(rows, dataset, strict=True):
        ids = encoded["input_ids"]
        if "labels" in encoded:
            mask = [int(label != -100) for label in encoded["labels"]]
        else:
            mask = encoded["completion_mask"]
        first = mask.index(1)
        prompt = tokenizer.apply_chat_template(
            row["messages"][:1], tokenize=False, add_generation_prompt=True
        )
        target = tokenizer.decode(ids[first:])
        if tokenizer.decode(ids[:first]) != prompt:
            raise ValueError("the training prompt differs from the inference prompt")
        if any(value != 1 for value in mask[first:]):
            raise ValueError("supervision is not one contiguous assistant target")
        if target.rstrip("\n") != row["messages"][1]["content"] + tokenizer.eos_token:
            raise ValueError("target text is altered, truncated or lacks its end token")
        supervised += sum(mask)
        longest = max(longest, len(ids))
    return {"rows": len(rows), "supervised_tokens": supervised, "longest_row": longest}


def adapter_digest(model: Any) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.named_parameters()):
        if "lora_" in name:
            digest.update(name.encode() + value.detach().float().cpu().numpy().tobytes())
    return digest.hexdigest()


def base_digest(model: Any) -> str:
    """Digest a fixed spread of frozen tensors; enough to expose any write to the foundation."""
    frozen = [(n, p) for n, p in sorted(model.named_parameters()) if "lora_" not in n]
    digest = hashlib.sha256()
    for _, value in frozen[:: max(1, len(frozen) // 40)]:
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def train(
    tokenizer: Any,
    model: Any,
    rows: list[dict[str, Any]],
    output: Path | str,
    *,
    epochs: int,
    batch_size: int = 2,
    learning_rate: float = 1e-4,
    fp16: bool = True,
    on_epoch: Any = None,
    max_train_tokens: int = MAX_TRAIN_TOKENS,
    seed: int = SEED,
) -> dict[str, Any]:
    """Fit a fresh rank-16 adapter with TRL. Fails on any non-finite or empty update."""
    torch, trl = import_module("torch"), import_module("trl")
    callback: Any = import_module("transformers").TrainerCallback

    data = import_module("datasets").Dataset.from_list(
        [{"prompt": row["messages"][:1], "completion": row["messages"][1:]} for row in rows]
    )
    norms: list[float] = []

    class Watch(callback):  # type: ignore[misc]
        def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **_: Any) -> None:
            if logs and "grad_norm" in logs:
                norms.append(float(logs["grad_norm"]))
                if not math.isfinite(float(logs["loss"])):
                    raise FloatingPointError("non-finite training loss")

        def on_epoch_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
            if on_epoch is not None:
                on_epoch(round(state.epoch), kw["model"])

    trainer = trl.SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=data,
        peft_config=import_module("peft").LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
        args=trl.SFTConfig(
            output_dir=str(output),
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            learning_rate=learning_rate,
            lr_scheduler_type="cosine",
            warmup_steps=5,
            max_grad_norm=1.0,
            fp16=fp16,
            bf16=False,
            gradient_checkpointing=True,
            max_length=max_train_tokens,
            packing=False,
            logging_steps=1,
            save_strategy="no",
            report_to="none",
            seed=seed,
            data_seed=seed,
        ),
        callbacks=[Watch()],
    )
    supervision = audit_supervision(tokenizer, trainer.train_dataset, rows)
    trainable = {n for n, p in trainer.model.named_parameters() if p.requires_grad}
    if not trainable or any("lora_" not in name for name in trainable):
        raise ValueError("only adapter parameters may train")
    before, frozen = adapter_digest(trainer.model), base_digest(trainer.model)
    began = time.monotonic()
    trainer.train()
    seconds = time.monotonic() - began
    after = adapter_digest(trainer.model)
    # FP16 loss scaling may skip a few overflowing updates; they are counted, never hidden.
    skipped = sum(not math.isfinite(value) for value in norms)
    if after == before or base_digest(trainer.model) != frozen:
        raise ValueError("training must change the adapter and only the adapter")
    if not any(math.isfinite(value) and value > 0 for value in norms) or skipped > 5:
        raise ValueError("training lacks finite nonzero gradients")
    if any(
        not torch.isfinite(p).all() for n, p in trainer.model.named_parameters() if "lora_" in n
    ):
        raise ValueError("non-finite adapter")
    trainer.model.save_pretrained(str(output))
    history = [
        {k: entry[k] for k in ("step", "epoch", "loss", "grad_norm", "learning_rate")}
        for entry in trainer.state.log_history
        if "grad_norm" in entry
    ]
    metrics = {
        **supervision,
        "epochs": epochs,
        "batch_size": batch_size,
        "updates": trainer.state.global_step,
        "skipped_updates": skipped,
        "seconds": round(seconds, 1),
        "trained_tensors": len(trainable),
        "adapter_sha256": after,
        "history": history,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
    }
    Path(output, "metrics.json").write_text(json.dumps(metrics, indent=1))
    return metrics


def release(*_: Any) -> None:
    torch = import_module("torch")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
