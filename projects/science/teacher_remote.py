"""RES-1029 GPU worker: an open-weight teacher, then an independent open-weight reviewer.

One T4 holds one model at a time. Both run in our own runtime at pinned revisions in 4-bit NF4,
through the existing RES-960 slot decoder. Each reply is written the moment it ends. Repository
grades, bank answers and earlier model replies are never sent here as authoring material.
"""

from __future__ import annotations

import gc
import hashlib
import json
import shutil
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path
from typing import Any

from projects.reason.conversation import recovery_remote as remote
from projects.reason.conversation import recovery_worker as native
from projects.reason.conversation import worker
from projects.reason.conversation.recovery_decode import Request
from projects.reason.conversation.recovery_decode import run as decode
from projects.science import teacher_prompts as prompts

MODULE = "projects.science.teacher_remote"
SEED = 1029
MODELS: dict[str, dict[str, Any]] = {
    "teacher": {
        "repository": "Qwen/Qwen3-14B",
        "revision": "40c069824f4251a91eefaf281ebe4c544efd3e18",
        "stop_ids": (151645, 151643),
        "sampling": {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20},
        "template": {"enable_thinking": False},
        "budget": 1024,
        "prompt_limit": 1792,
        "files": {
            "config.json": "e73c3664ca09b10a673fef0c22e8a6b456201d49bd4713c9691f775720e8857a",
            "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
            "tokenizer_config.json": (
                "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101"
            ),
            "LICENSE": "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
        },
    },
    "reviewer": {
        "repository": "microsoft/phi-4",
        "revision": "2db69c1c3e91a05d2c64a3185acfbaf36f744e25",
        "stop_ids": (100265, 100257),
        # Near-greedy: the decoder's top-1 cut makes the choice deterministic.
        "sampling": {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 1},
        "template": {},
        "budget": 384,
        "prompt_limit": 2304,
        "files": {
            "config.json": "07eedad2c48798b6e3728e4a1b75e0e092019a375ba725a40e40c78d13664045",
            "tokenizer.json": "9f38d05d9d25756bb2f181ab5a0cebcd59e638df10336fc7ed1010f7296d0298",
            "tokenizer_config.json": (
                "2b707658c7c2b41580155a45503d7d3b42dc2f530bef678f67a39bf5d10b0510"
            ),
            "LICENSE": "c49419617a6070bcb197cfe272f7007fdec3e790dbb529cb995473bd69c0bd51",
        },
    },
    # The student's untouched foundation answers only the retention prompts.
    "foundation": {
        "repository": worker.MODEL,
        "revision": worker.REVISION,
        "stop_ids": native.STOP_IDS,
        "sampling": worker.SAMPLING,
        "template": {},
        "budget": 1536,
        "prompt_limit": 512,
        "files": native._TOKENIZER_FILES,
    },
}
SLOTS = {"teacher": 12, "reviewer": 12, "foundation": 16}
MIN_FREE_BYTES = 75 * 1024**3


def patch_masks() -> None:
    """Phi-3 builds its own mask. Hand it the slot decoder's prepared mask unchanged."""
    module: Any = import_module("transformers.models.phi3.modeling_phi3")

    def prepared(*_: Any, attention_mask: Any = None, **__: Any) -> Any:
        return attention_mask["full_attention"]

    module.create_causal_mask = prepared
    module.create_sliding_window_causal_mask = prepared


def fetch(role: str) -> Path:
    spec = MODELS[role]
    snapshot = Path(
        import_module("huggingface_hub").snapshot_download(
            spec["repository"],
            revision=spec["revision"],
            allow_patterns=["*.safetensors", "*.json", "*.txt", "LICENSE"],
        )
    )
    if snapshot.name != spec["revision"]:
        raise ValueError(f"{role}: snapshot differs from the pinned revision")
    for name, expected in spec["files"].items():
        if hashlib.sha256((snapshot / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{role}: pinned asset differs: {name}")
    return snapshot


def load(role: str) -> tuple[Any, Any]:
    torch, transformers = import_module("torch"), import_module("transformers")
    snapshot = fetch(role)
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(snapshot))
    if tokenizer.eos_token_id not in MODELS[role]["stop_ids"]:
        raise ValueError(f"{role}: unexpected chat end token")
    if role == "reviewer":
        patch_masks()
    model = transformers.AutoModelForCausalLM.from_pretrained(
        str(snapshot),
        device_map={"": 0},
        dtype=torch.float16,
        attn_implementation="sdpa",
        quantization_config=transformers.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
        ),
    )
    return tokenizer, model.eval()


def generate(
    role: str, tokenizer: Any, model: Any, rows: list[dict[str, Any]], output: Path, base: int
) -> dict[str, dict[str, Any]]:
    """One reply per registered row. A reply that reaches the budget is kept as ``length``."""
    spec = MODELS[role]
    if len({row["id"] for row in rows}) != len(rows) or not rows:
        raise ValueError("empty job or repeated row")
    encoded, oversized = [], []
    for row in rows:
        if [m["role"] for m in row["messages"]] != ["user"]:
            raise ValueError("generation accepts one user turn")
        tokens = list(
            tokenizer.apply_chat_template(
                row["messages"], tokenize=True, add_generation_prompt=True, **spec["template"]
            )
        )
        encoded.append(tokens)
        # One long prompt must not end a paid session. It is recorded and never generated.
        if len(tokens) > spec["prompt_limit"]:
            oversized.append(len(encoded) - 1)
    began, replies = time.monotonic(), {}
    with output.open("x", encoding="utf-8") as stream:

        def finished(request: Request) -> None:
            row, reply = rows[request.key], request.reply
            stopped = reply[-1] in spec["stop_ids"]
            text = tokenizer.decode(reply[:-1] if stopped else reply, skip_special_tokens=True)
            record = {
                "id": row["id"],
                "role": role,
                "seed": request.seed,
                "prompt_sha256": hashlib.sha256(row["messages"][0]["content"].encode()).hexdigest(),
                "prompt_tokens": len(request.tokens),
                "tokens": len(reply),
                "finish": "eos" if stopped else "length",
                "text": text,
                "job_seconds": round(time.monotonic() - began, 3),
            }
            replies[row["id"]] = record
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()

        for index in oversized:
            row = rows[index]
            replies[row["id"]] = {"id": row["id"], "role": role, "finish": "prompt_limit"} | {
                "prompt_sha256": hashlib.sha256(row["messages"][0]["content"].encode()).hexdigest(),
                "tokens": 0,
                "text": "",
            }
            stream.write(json.dumps(replies[row["id"]]) + "\n")
        requests = [
            Request(i, tokens, spec["budget"], SEED * 100_000 + base + i)
            for i, tokens in enumerate(encoded)
            if i not in oversized
        ]
        if not requests:
            return replies
        decode(
            model,
            requests,
            slots=SLOTS[role],
            capacity=max(len(r.tokens) for r in requests) + spec["budget"],
            stop_ids=spec["stop_ids"],
            sampling=spec["sampling"],
            finished=finished,
            label=output.stem,
        )
    seconds = time.monotonic() - began
    total = sum(r["tokens"] for r in replies.values())
    print(f"{output.stem}: {len(rows)} rows {total} tokens {seconds:.0f}s", flush=True)
    return replies


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def run(directory: Path) -> None:
    request = json.loads((directory / "dispatch.json").read_bytes())
    if set(request) != {"mission", "stage", "base", "jobs"} or request["mission"] != "RES-1029":
        raise ValueError("unregistered dispatch")
    output = directory / "output"
    output.mkdir(exist_ok=False)
    remote._verify_runtime(output)
    if shutil.disk_usage(output).free < MIN_FREE_BYTES:
        raise RuntimeError("insufficient disk for both pinned models")
    torch = import_module("torch")
    started, timing = time.monotonic(), {}
    packets = _rows(directory / "packets.jsonl")
    replies: dict[str, dict[str, Any]] = {}
    if "teacher" in request["jobs"]:
        tokenizer, model = load("teacher")
        timing["teacher_loaded"] = round(time.monotonic() - started, 1)
        rows = [
            {
                "id": p["id"],
                "messages": [{"role": "user", "content": prompts.teacher_prompt(p)}],
            }
            for p in packets
        ]
        replies = generate(
            "teacher", tokenizer, model, rows, output / "teacher.jsonl", request["base"]
        )
        del tokenizer, model
        gc.collect()
        torch.cuda.empty_cache()
    if "reviewer" in request["jobs"]:
        tokenizer, model = load("reviewer")
        timing["reviewer_loaded"] = round(time.monotonic() - started, 1)
        controls = directory / "controls.jsonl"
        if controls.is_file():
            generate(
                "reviewer", tokenizer, model, _rows(controls), output / "controls.jsonl", 50_000
            )
        if reviews := prompts.review_requests(packets, replies):
            generate("reviewer", tokenizer, model, reviews, output / "reviews.jsonl", 60_000)
        del tokenizer, model
        gc.collect()
        torch.cuda.empty_cache()
    if "foundation" in request["jobs"]:
        tokenizer, model = load("foundation")
        generate(
            "foundation",
            tokenizer,
            model,
            _rows(directory / "retention.jsonl"),
            output / "retention.jsonl",
            80_000,
        )
    remote._write(
        output / "finished.json",
        json.dumps(
            {
                "elapsed_seconds": round(time.monotonic() - started, 1),
                "timing": timing,
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "models": {r: MODELS[r]["revision"] for r in request["jobs"]},
            }
        ).encode(),
    )


def launch(directory: Path) -> int:
    code = 1
    with (directory / "worker.log").open("a", encoding="utf-8", buffering=1) as log:
        try:
            python = remote._environment(directory, log)
            code = subprocess.run(
                [python, "-m", MODULE, "run", str(directory)],
                cwd=directory,
                env=remote._clean(),
                check=False,
                stdout=log,
                stderr=subprocess.STDOUT,
            ).returncode
        except Exception as error:
            print(f"{type(error).__name__}: {error}", file=log, flush=True)
        finally:
            remote._write(directory / "exit.json", json.dumps({"returncode": code}).encode())
    return code


def start(directory: Path) -> int:
    """Detach the worker once. A repeated start reports the first process."""
    record = directory / "pid.json"
    if not record.is_file():
        process = subprocess.Popen(
            [sys.executable, "-m", MODULE, "launch", str(directory)],
            cwd=directory,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        remote._write(record, json.dumps({"pid": process.pid}).encode())
    return int(json.loads(record.read_bytes())["pid"])


if __name__ == "__main__":
    command, location = sys.argv[1], Path(sys.argv[2])
    if command == "launch":
        sys.exit(launch(location))
    if command != "run":
        raise SystemExit("unregistered remote command")
    run(location)
