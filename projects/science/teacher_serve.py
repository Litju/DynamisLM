"""RES-1029 GPU worker: an open-weight teacher and an independent open-weight reviewer on llama.cpp.

One T4 serves one model at a time from a pinned release build and pinned GGUF files. Standard
library only, so a stage needs no package installation. Downloads stay on the VM between stages
of one allocation. Each reply is written the moment it ends. Bank answers, repository grades and
earlier model replies are never sent here.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from projects.reason.conversation import recovery_remote as remote
from projects.science import teacher_prompts as prompts

MODULE = "projects.science.teacher_serve"
SEED = 1029
PORT = 8901
RELEASE = "https://github.com/ggml-org/llama.cpp/releases/download/b13368/"
ENGINE = {
    "llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz": (
        "ded84158a9ea5af84349398dee449a17ab266584a2aa77ddfd1cf8dd7729cf82"
    ),
    "cudart-llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz": (
        "c9bd3c9415eecbd5295e160845264d153e6715977be83b3469130d2900f5bc22"
    ),
}
MODELS: dict[str, dict[str, Any]] = {
    # The same Qwen3-14B as the first pilot, in the publisher's own 4-bit file and with its
    # reasoning on. The first pilot's false equations came from replies written without it.
    "teacher": {
        "repository": "Qwen/Qwen3-14B-GGUF",
        "revision": "530227a7d994db8eca5ab5ced2fb692b614357fd",
        "file": "Qwen3-14B-Q4_K_M.gguf",
        "sha256": "500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0",
        "licence": "Apache-2.0",
        "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
        "template": {"enable_thinking": True},
        "budget": 4096,
        "prompt_limit": 1792,
        "slots": 10,
        "server": ("--cache-type-k", "q8_0", "--cache-type-v", "q8_0"),
    },
    # Another developer, another architecture, and trained in this 4-bit format.
    "reviewer": {
        "repository": "ggml-org/gpt-oss-20b-GGUF",
        "revision": "41e8a94d15d62070b36cf4553a0250717ecf46b8",
        "file": "gpt-oss-20b-MXFP4.gguf",
        "sha256": "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901",
        "licence": "Apache-2.0",
        "sampling": {"temperature": 0.5, "top_p": 1.0, "top_k": 0, "min_p": 0.0},
        "template": {"reasoning_effort": "medium"},
        "budget": 3072,
        "prompt_limit": 2560,
        "slots": 8,
        "server": (),
    },
}
MIN_FREE_BYTES = 40 * 1024**3
# The release ships T4 kernels as PTX, so the driver compiles them at the first load.
START_SECONDS = 900
REPLY_SECONDS = 1500


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(url: str, target: Path, expected: str) -> Path:
    """Download once and verify every byte. A failed transfer is retried, a wrong file is not."""
    marker = target.with_name(target.name + ".verified")
    if marker.is_file() and marker.read_text() == expected:
        return target
    for attempt in range(4):
        result = subprocess.run(
            ["curl", "-sSfL", "--retry", "3", "-C", "-", "-o", str(target), url], check=False
        )
        if result.returncode == 0:
            break
        time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"download failed: {target.name}")
    if digest(target) != expected:
        raise ValueError(f"pinned file differs: {target.name}")
    marker.write_text(expected)
    return target


def engine(home: Path) -> Path:
    unpacked = home / "engine"
    if not (home / "engine.ready").is_file():
        shutil.rmtree(unpacked, ignore_errors=True)
        unpacked.mkdir(parents=True)
        for name, expected in ENGINE.items():
            with tarfile.open(fetch(RELEASE + name, home / name, expected)) as archive:
                archive.extractall(unpacked, filter="data")
        (home / "engine.ready").touch()
    found = sorted(unpacked.rglob("llama-server"))
    if len(found) != 1:
        raise RuntimeError("the pinned release has no single server binary")
    return found[0]


def weights(role: str, home: Path) -> Path:
    spec = MODELS[role]
    url = f"https://huggingface.co/{spec['repository']}/resolve/{spec['revision']}/{spec['file']}"
    return fetch(url, home / spec["file"], spec["sha256"])


def _call(path: str, body: dict[str, Any] | None = None, timeout: float = 30) -> dict[str, Any]:
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        answer: dict[str, Any] = json.loads(response.read())
    return answer


def _command(binary: Path, model: Path, spec: dict[str, Any], slots: int, gpu: bool) -> list[str]:
    per_slot = spec["prompt_limit"] + spec["budget"] + 64
    return [
        str(binary), "--model", str(model), "--host", "127.0.0.1", "--port", str(PORT),
        "--parallel", str(slots), "--ctx-size", str(slots * per_slot), "--no-kv-unified",
        "--n-gpu-layers", "999" if gpu else "0", "--jinja", "--reasoning-format", "deepseek",
        "--chat-template-kwargs", json.dumps(spec["template"]), "--no-ui",
        "--no-context-shift", "--cache-ram", "0", "--fit", "off", *spec["server"],
    ]  # fmt: skip


def _environment(binary: Path) -> dict[str, str]:
    """The engine's own libraries first, then the driver's. Colab keeps libcuda off ldconfig."""
    own = sorted({str(p.parent) for p in binary.parent.parent.rglob("*.so*")})
    inherited = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
    return os.environ | {
        "LD_LIBRARY_PATH": ":".join([*own, *inherited, "/usr/lib64-nvidia"]),
        "CUDA_CACHE_MAXSIZE": str(4 * 1024**3),
    }


@contextmanager
def serve(role: str, binary: Path, model: Path, log: Path, gpu: bool = True) -> Iterator[int]:
    """Start the server, with fewer slots if the first choice does not fit, and always stop it."""
    spec, slots = MODELS[role], MODELS[role]["slots"]
    environment = _environment(binary)
    if gpu:
        listed = subprocess.run(
            [str(binary), "--list-devices"],
            capture_output=True, text=True, env=environment, check=False,
        )  # fmt: skip
        print((listed.stdout + listed.stderr)[-600:], flush=True)
        if "CUDA" not in listed.stdout + listed.stderr:
            raise RuntimeError("the engine sees no CUDA device")
    while True:
        with log.open("a", encoding="utf-8") as stream:
            process = subprocess.Popen(
                _command(binary, model, spec, slots, gpu),
                stdout=stream, stderr=subprocess.STDOUT, env=environment,
            )  # fmt: skip
        deadline, ready = time.monotonic() + START_SECONDS, False
        while time.monotonic() < deadline and process.poll() is None:
            try:
                if _call("/health", timeout=5).get("status") == "ok":
                    ready = True
                    break
            except (OSError, ValueError):
                time.sleep(2)
        if ready:
            break
        process.kill()
        process.wait()
        if slots <= 4:
            raise RuntimeError(f"{role}: the server did not start")
        slots -= 2
        print(f"{role}: retrying with {slots} slots", flush=True)
    try:
        yield slots
    finally:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _reply(spec: dict[str, Any], row: dict[str, Any], seed: int) -> dict[str, Any]:
    body = {
        "messages": row["messages"], "max_tokens": spec["budget"], "seed": seed,
        "cache_prompt": False, **spec["sampling"],
    }  # fmt: skip
    for attempt in range(3):
        try:
            return _call("/v1/chat/completions", body, REPLY_SECONDS)
        except urllib.error.HTTPError as error:
            # The server refused this request, for example because the prompt is too long.
            return {"error": f"{error.code}: {error.read()[:300].decode(errors='replace')}"}
        except (OSError, ValueError) as error:
            failure = f"{type(error).__name__}: {error}"
            time.sleep(2 * (attempt + 1))
    return {"error": failure}


def generate(
    role: str,
    rows: list[dict[str, Any]],
    slots: int,
    output: Path,
    base: int,
    until: float = float("inf"),
) -> dict[str, dict[str, Any]]:
    """One reply per registered row. A reply that reaches the budget is kept as ``length``.

    No row starts after ``until`` (monotonic), so a slow stage still ends with what it has.
    """
    spec = MODELS[role]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("empty job or repeated row")
    if any([m["role"] for m in row["messages"]] != ["user"] for row in rows):
        raise ValueError("generation accepts one user turn")
    replies: dict[str, dict[str, Any]] = {}
    began, reported = time.monotonic(), time.monotonic()
    lock = threading.Lock()

    def one(position: int) -> dict[str, Any] | None:
        if time.monotonic() > until:
            return None
        row, seed = rows[position], SEED * 100_000 + base + position
        answer = _reply(spec, row, seed)
        record: dict[str, Any] = {
            "id": row["id"],
            "role": role,
            "seed": seed,
            "prompt_sha256": hashlib.sha256(row["messages"][0]["content"].encode()).hexdigest(),
        }
        if "error" in answer:
            return record | {"finish": "error", "error": answer["error"], "tokens": 0, "text": ""}
        choice, usage = answer["choices"][0], answer["usage"]
        return record | {
            "prompt_tokens": usage["prompt_tokens"],
            "tokens": usage["completion_tokens"],
            "finish": "eos" if choice["finish_reason"] == "stop" else "length",
            "text": choice["message"].get("content") or "",
            "reasoning": choice["message"].get("reasoning_content") or "",
        }

    with (
        output.open("x", encoding="utf-8") as stream,
        concurrent.futures.ThreadPoolExecutor(slots) as pool,
    ):
        for done in concurrent.futures.as_completed(pool.submit(one, i) for i in range(len(rows))):
            result = done.result()
            if result is None:
                continue
            record = result | {"job_seconds": round(time.monotonic() - began, 3)}
            with lock:
                replies[record["id"]] = record
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
            if time.monotonic() - reported >= 60:
                reported = time.monotonic()
                tokens = sum(r["tokens"] for r in replies.values())
                print(
                    f"{output.stem}: {len(replies)}/{len(rows)} "
                    f"{tokens / (reported - began):.1f} tokens/s",
                    flush=True,
                )
    tokens, seconds = sum(r["tokens"] for r in replies.values()), time.monotonic() - began
    print(
        f"{output.stem}: {len(replies)} of {len(rows)} rows {tokens} tokens {seconds:.0f}s",
        flush=True,
    )
    return replies


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _accelerator(output: Path) -> None:
    query = "name,driver_version,memory.total"
    card = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"], text=True
    ).strip()
    if "T4" not in card or "\n" in card:
        raise RuntimeError("the approved workload requires one T4")
    free = shutil.disk_usage(output).free
    if free < MIN_FREE_BYTES:
        raise RuntimeError("insufficient disk for both pinned models")
    remote._write(
        output / "runtime.json",
        json.dumps(
            {"device": card, "free_disk_bytes": free, "engine": ENGINE, "python": sys.version}
        ).encode(),
    )


def _require_offload(model: Path) -> int:
    """A build that silently falls back to the CPU would burn the whole allocation."""
    used = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    )
    mebibytes = int(used.strip())
    if mebibytes * 1024**2 < 0.9 * model.stat().st_size:
        raise RuntimeError("the server did not place the model on the GPU")
    return mebibytes


def run(directory: Path, gpu: bool = True) -> None:
    request = json.loads((directory / "dispatch.json").read_bytes())
    if (
        set(request) != {"mission", "stage", "base", "jobs", "review_every"}
        or request["mission"] != "RES-1029"
        or request["jobs"] not in (["controls"], ["teacher", "reviews"])
    ):
        raise ValueError("unregistered dispatch")
    output, home = directory / "output", directory.parent / "models"
    output.mkdir(exist_ok=False)
    home.mkdir(exist_ok=True)
    if gpu:
        _accelerator(output)
    started, timing = time.monotonic(), {}
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        # Both models are needed within one allocation, so the slow downloads overlap.
        waiting = {role: pool.submit(weights, role, home) for role in ("reviewer", "teacher")}
        binary = pool.submit(engine, home).result()
        paths = {role: job.result() for role, job in waiting.items()}
    timing["fetched"] = round(time.monotonic() - started, 1)
    slots_used: dict[str, int] = {}
    memory: dict[str, int] = {}

    def job(role: str, rows: list[dict[str, Any]], name: str, base: int) -> dict[str, Any]:
        log = output / f"server-{role}.log"
        with serve(role, binary, paths[role], log, gpu) as slots:
            if gpu:
                memory[role] = _require_offload(paths[role])
            slots_used[role] = slots
            timing[f"{role}_ready"] = round(time.monotonic() - started, 1)
            return generate(role, rows, slots, output / f"{name}.jsonl", base)

    if request["jobs"] == ["controls"]:
        job("reviewer", _rows(directory / "controls.jsonl"), "controls", request["base"])
    else:
        packets = _rows(directory / "packets.jsonl")
        asked = [
            {"id": p["id"], "messages": [{"role": "user", "content": prompts.teacher_prompt(p)}]}
            for p in packets
        ]
        replies = job("teacher", asked, "teacher", request["base"])
        reviews = prompts.review_requests(packets, replies, request["review_every"])
        if reviews:
            job("reviewer", reviews, "reviews", request["base"] + 50_000)
        else:
            # Every row was refused by a check. That is a result, not a missing file.
            (output / "reviews.jsonl").touch()
    remote._write(
        output / "finished.json",
        json.dumps(
            {
                "elapsed_seconds": round(time.monotonic() - started, 1),
                "timing": timing,
                "slots": slots_used,
                "memory_used_mib": memory,
                "models": {role: MODELS[role]["sha256"] for role in slots_used},
            }
        ).encode(),
    )


def launch(directory: Path) -> int:
    """Run and always leave an exit record that the controller can read."""
    code = 1
    with (directory / "worker.log").open("a", encoding="utf-8", buffering=1) as log:
        try:
            code = subprocess.run(
                [sys.executable, "-u", "-m", MODULE, "run", str(directory)],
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
