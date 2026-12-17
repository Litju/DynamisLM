"""Resumable, monitored execution driver for the frozen RES-947 six-arm pilot.

Owner-authorized workload (RES-947, 2026-12-17), implemented exactly:

* frozen plan ``46c19823…`` and curriculum ``reason-c12-pilot/1.0.0``;
* pinned native Qwen3-1.7B, four CPU threads, a monitored 14 GiB process-tree budget;
* serial training of B, C, D, E and F: one epoch, 128 singleton updates, six hours per arm;
* real-weight PEFT-to-GGUF conversion, the frozen Q8_0 equivalence and serving gate;
* at most 480 development generations over the six arms, 1,792 tokens and 600 s each;
* the frozen stopping rules and equivalence thresholds, applied mechanically.

Stages: ``preflight`` → ``train`` (B..F) → ``convert`` → ``gate`` → ``generate`` →
``analyze``. All state lives in a private 0700 run directory outside Git. The parent
process is the only writer of an append-only, fsynced, hash-chained JSONL ledger; every
heavy stage runs in a child worker in its own session under the process-tree monitor.
Workers publish their outputs as immutable files, which the parent verifies by digest and
records. On restart, completed work is verified and skipped, partial training resumes from
its last checkpoint and partial generation resumes per case.

Real execution (owner-authorized only):

    python -m projects.reason.pilot_run run --run-dir <new dir outside Git> \\
        --snapshot <pinned Qwen3-1.7B> --gguf <pinned Q8_0 GGUF> \\
        --llama-source <llama.cpp@0a59041a> --llama-binary <pinned llama-server> \\
        --isolation-evidence <custodian PASS evidence JSON>
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import json
import os
import resource
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from dynamislm.serialization import canonical_hash
from projects.action.inference.a03_model_core import digest
from projects.reason.environments import Environment
from projects.reason.experiment_ledger import publish as publish_hardlink
from projects.reason.pilot_curriculum import PILOT_VERSION
from projects.reason.pilot_experiment import (
    DEADLINE_SECONDS,
    EXPERIMENT_VERSION,
    GENERATION_CAP_TOKENS,
    PilotArm,
)

RUN_VERSION = "reason-c12-pilot-run/1.0.0"
PLAN_SHA256 = "sha256:46c19823e3b688c723e8ba77d604242345ed3ac11fc9b286824cf8f92a7bd795"
TRAINED_ARMS = (PilotArm.B, PilotArm.C, PilotArm.D, PilotArm.E, PilotArm.F)
GIB = 2**30
GENESIS = "genesis"
HEARTBEAT_SECONDS = 5.0


class RunRefusedError(RuntimeError):
    """The run cannot proceed safely; nothing was changed."""


class RunHaltedError(RuntimeError):
    """A stage stopped abnormally; the run is resumable from the ledger."""


@dataclass(frozen=True)
class Limits:
    """Owner-authorized ceilings. The CLI always uses ``PRODUCTION_LIMITS``."""

    training_seconds_per_arm: float = 6 * 3600.0
    updates_per_arm: int = 128
    memory_budget_bytes: int = 14 * GIB
    # Stop below the budget so that sampling latency cannot carry the tree past it; the
    # same 13.5 GiB stop and 2 GiB host headroom supervised RES-947's earlier native runs.
    rss_stop_bytes: int = 27 * GIB // 2
    min_available_bytes: int = 2 * GIB
    max_generations: int = 480
    generation_cap_tokens: int = GENERATION_CAP_TOKENS
    generation_deadline_seconds: float = float(DEADLINE_SECONDS)
    cpu_threads: int = 4
    gate_min_target_tokens: int = 1000

    def __post_init__(self) -> None:
        if (
            not 0 < self.training_seconds_per_arm
            or not 0 < self.rss_stop_bytes <= self.memory_budget_bytes
            or self.min_available_bytes < 0
            or not 0 < self.max_generations
            or not 0 < self.generation_cap_tokens
            or not 0 < self.generation_deadline_seconds
            or not 0 < self.updates_per_arm
            or not 0 < self.cpu_threads
        ):
            raise ValueError("invalid pilot run limits")


PRODUCTION_LIMITS = Limits()


def arm_slug(arm: PilotArm) -> str:
    return arm.value.lower()


def _canonical_line(record: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def _sha(data: bytes) -> str:
    import hashlib

    return "sha256:" + hashlib.sha256(data).hexdigest()


def _fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            os.fsync(fd)
        except OSError as exc:
            # Drive FUSE can flush regular files without supporting directory fsync.
            if exc.errno not in {errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP}:
                raise
    finally:
        os.close(fd)


def _replace_bytes(path: Path, raw: bytes) -> None:
    fd, pending = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(pending, path)
        _fsync_directory(path.parent)
    finally:
        Path(pending).unlink(missing_ok=True)
    if path.read_bytes() != raw:
        raise RunRefusedError(f"readback differs after publishing {path.name}")


def publish(path: Path, raw: bytes) -> None:
    try:
        publish_hardlink(path, raw)
    except OSError as exc:
        if exc.errno not in {errno.EPERM, errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP}:
            raise
        # The controller lock and unique stage paths give Drive one writer per artifact.
        if path.exists():
            if path.read_bytes() != raw:
                raise ValueError(f"immutable pilot artifact differs: {path.name}") from None
        else:
            _replace_bytes(path, raw)


def write_json(path: Path, value: Mapping[str, Any]) -> str:
    """Publish an immutable JSON artifact; return its digest."""
    raw = _canonical_line(value)
    publish(path, raw)
    return _sha(raw)


def read_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular run artifact: {path.name}")
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"run artifact is not a JSON object: {path.name}")
    return value


# --- ledger ------------------------------------------------------------------------------


class Ledger:
    """Append-only JSONL; each line names the digest of the previous line."""

    def __init__(self, path: Path, *, atomic: bool = False) -> None:
        self.path = path
        self.atomic = atomic
        self.raw = b""
        self.records: list[dict[str, Any]] = []
        self._head = GENESIS
        if path.exists():
            raw = path.read_bytes()
            if raw and not raw.endswith(b"\n"):
                raise RunRefusedError("ledger ends in a torn line; inspect it before resuming")
            for number, line in enumerate(raw.splitlines(keepends=True)):
                record = json.loads(line)
                if (
                    not isinstance(record, dict)
                    or record.get("seq") != number
                    or record.get("prev") != self._head
                    or _canonical_line(record) != line
                ):
                    raise RunRefusedError(f"ledger chain is broken at line {number}")
                self.records.append(record)
                self._head = _sha(line)
            self.raw = raw

    @property
    def head(self) -> str:
        return self._head

    def append(self, kind: str, **fields: Any) -> dict[str, Any]:
        record = {"seq": len(self.records), "prev": self._head, "kind": kind, **fields}
        line = _canonical_line(record)
        if self.atomic:
            updated = self.raw + line
            _replace_bytes(self.path, updated)
            self.raw = updated
        else:
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                if os.write(fd, line) != len(line):
                    raise OSError("short ledger write")
                os.fsync(fd)
            finally:
                os.close(fd)
            _fsync_directory(self.path.parent)
        self.records.append(record)
        self._head = _sha(line)
        return record

    def of(self, kind: str, **match: Any) -> list[dict[str, Any]]:
        return [
            record
            for record in self.records
            if record["kind"] == kind and all(record.get(k) == v for k, v in match.items())
        ]


# --- process-tree monitoring -------------------------------------------------------------

PAGE = os.sysconf("SC_PAGE_SIZE")
TICKS = os.sysconf("SC_CLK_TCK")


@dataclass(frozen=True)
class TreeSample:
    pids: tuple[int, ...]
    rss_bytes: int
    swap_bytes: int
    cpu_seconds: dict[int, float]


def _stat_fields(pid: int) -> list[str]:
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()


def session_tree(session: int) -> TreeSample:
    """RSS, swap and CPU of every live process in a session (the worker and its servers)."""
    pids: list[int] = []
    rss = swap = 0
    cpu: dict[int, float] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        pid = int(entry.name)
        try:
            fields = _stat_fields(pid)
            if int(fields[3]) != session:
                continue
            rss += max(0, int(fields[21])) * PAGE
            cpu[pid] = (int(fields[11]) + int(fields[12])) / TICKS
            for line in (entry / "status").read_text().splitlines():
                if line.startswith("VmSwap:"):
                    swap += int(line.split()[1]) * 1024
            pids.append(pid)
        except (FileNotFoundError, ProcessLookupError, PermissionError, IndexError, ValueError):
            continue
    return TreeSample(tuple(sorted(pids)), rss, swap, cpu)


def host_available_bytes() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("procfs reports no MemAvailable")


def boot_id() -> str:
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


STALE_MARKERS = (b"projects.reason.pilot_run", b"llama-server")


def _cmdline(pid: int) -> bytes:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return b""


def kill_session(session: int, *, stale: bool = False) -> None:
    """SIGKILL every process of a session, including reparented llama-server children.

    ``stale`` (a session left by an interrupted driver) kills only processes whose command
    line is a pilot worker or a llama-server, so a reused session id is never harmed.
    """
    for pid in session_tree(session).pids:
        if stale and not any(marker in _cmdline(pid) for marker in STALE_MARKERS):
            continue
        with _suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGKILL)


@contextmanager
def _suppress(*errors: type[BaseException]) -> Iterator[None]:
    try:
        yield
    except errors:
        pass


@dataclass(frozen=True)
class SessionOutcome:
    """``status``: exited, failed, memory-budget-exceeded, deadline-exceeded, interrupted."""

    status: str
    returncode: int | None
    wall_seconds: float
    cpu_seconds: float
    peak_tree_rss_bytes: int
    min_available_bytes: int | None
    detail: str | None = None


Sampler = Callable[[int], TreeSample]


class Launcher(Protocol):
    def run(
        self, task: Mapping[str, Any], *, hard_deadline: float | None, heartbeat: Path
    ) -> SessionOutcome: ...


class MonitoredLauncher:
    """Run one task in a fresh session; kill the whole tree on budget or deadline.

    The tree is every process whose session is the worker's, which includes the
    ``llama-server`` children that ``open_adapter_gguf`` starts. Kill conditions:
    process-tree RSS at or above ``rss_stop_bytes`` (below the 14 GiB budget), any tree
    swap, host ``MemAvailable`` below the headroom, or the hard deadline.
    """

    def __init__(
        self,
        run_dir: Path,
        limits: Limits,
        *,
        command: Callable[[Mapping[str, Any]], list[str]] | None = None,
        sampler: Sampler = session_tree,
        available: Callable[[], int] = host_available_bytes,
        poll_seconds: float = 0.15,
    ) -> None:
        self.run_dir = run_dir
        self.limits = limits
        self.command = command or self._worker_command
        self.sampler = sampler
        self.available = available
        self.cuda = False
        self.poll_seconds = poll_seconds

    def _worker_command(self, task: Mapping[str, Any]) -> list[str]:
        return [
            sys.executable,
            "-B",
            "-m",
            "projects.reason.pilot_run",
            "worker",
            str(self.run_dir),
            str(task["session"]),
        ]

    def run(
        self, task: Mapping[str, Any], *, hard_deadline: float | None, heartbeat: Path
    ) -> SessionOutcome:
        threads = str(self.limits.cpu_threads)
        env = {
            **os.environ,
            **(
                {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
                if self.cuda
                else {"CUDA_VISIBLE_DEVICES": ""}
            ),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "OMP_NUM_THREADS": threads,
            "MKL_NUM_THREADS": threads,
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        log = self.run_dir / "sessions" / f"{task['session']:05d}.log"
        started = time.monotonic()
        with log.open("ab") as stream:
            process = subprocess.Popen(
                self.command(task),
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=stream,
                env=env,
                start_new_session=True,
            )
        session = process.pid
        peak = 0
        minimum: int | None = None
        cpu: dict[int, float] = {}
        reason: str | None = None
        detail: str | None = None
        last_beat = 0.0
        rusage = None
        returncode: int | None = None
        try:
            while True:
                waited, status, usage = os.wait4(process.pid, os.WNOHANG)
                if waited:
                    rusage = usage
                    returncode = os.waitstatus_to_exitcode(status)
                    break
                sample = self.sampler(session)
                for pid, seconds in sample.cpu_seconds.items():
                    cpu[pid] = max(cpu.get(pid, 0.0), seconds)
                peak = max(peak, sample.rss_bytes)
                available = self.available()
                minimum = available if minimum is None else min(minimum, available)
                now = time.monotonic()
                if sample.rss_bytes >= self.limits.rss_stop_bytes:
                    reason = "memory-budget-exceeded"
                    detail = f"process-tree RSS {sample.rss_bytes} bytes"
                elif sample.swap_bytes:
                    reason = "memory-budget-exceeded"
                    detail = f"process-tree swap {sample.swap_bytes} bytes"
                elif available < self.limits.min_available_bytes:
                    reason = "memory-budget-exceeded"
                    detail = f"host MemAvailable {available} bytes below headroom"
                elif hard_deadline is not None and now >= hard_deadline:
                    reason = "deadline-exceeded"
                    detail = "hard deadline reached"
                if now - last_beat >= HEARTBEAT_SECONDS or reason:
                    last_beat = now
                    _heartbeat(heartbeat, session, started, sum(cpu.values()), peak, minimum)
                if reason:
                    kill_session(session)
                    _, status, rusage = os.wait4(process.pid, 0)
                    returncode = os.waitstatus_to_exitcode(status)
                    break
                time.sleep(self.poll_seconds)
        except BaseException:
            kill_session(session)
            with _suppress(ChildProcessError):
                os.wait4(process.pid, 0)
            _heartbeat(heartbeat, session, started, sum(cpu.values()), peak, minimum)
            raise
        finally:
            # Nothing of the session may outlive the stage (e.g. an orphaned llama-server).
            kill_session(session)
        waited_cpu = 0.0 if rusage is None else rusage.ru_utime + rusage.ru_stime
        wall = time.monotonic() - started
        if reason is None:
            reason = "exited" if returncode == 0 else "failed"
        return SessionOutcome(
            reason,
            returncode,
            wall,
            max(waited_cpu, sum(cpu.values())),
            peak,
            minimum,
            detail,
        )


def _heartbeat(
    path: Path, session: int, started: float, cpu: float, peak: int, minimum: int | None
) -> None:
    pending = path.with_suffix(".writing")
    pending.write_text(
        json.dumps(
            {
                "session_id": session,
                "boot_id": boot_id(),
                "wall_seconds": time.monotonic() - started,
                "cpu_seconds": cpu,
                "peak_tree_rss_bytes": peak,
                "min_available_bytes": minimum,
            },
            sort_keys=True,
        )
    )
    os.replace(pending, path)


# --- backend seam --------------------------------------------------------------------------


class Server(Protocol):
    def generate(
        self, arm: PilotArm, case: Environment, *, cap: int, deadline_seconds: float
    ) -> dict[str, Any]:
        """Return token_ids, text, new_tokens, prompt_tokens, wall_seconds and finish_reason
        (``eos``, ``length`` or ``deadline``)."""
        ...


class Backend(Protocol):
    def preflight(self, run_dir: Path, limits: Limits) -> dict[str, Any]: ...

    def development_cases(self) -> tuple[Environment, ...]: ...

    def calibrate(self, limits: Limits) -> dict[str, Any]: ...

    def train(
        self,
        arm: PilotArm,
        bundle: Path,
        output: Path,
        *,
        resume: tuple[Path, str] | None,
        deadline: float,
        emit: Callable[[dict[str, Any]], None],
        stop_at: int | None = None,
    ) -> dict[str, Any]: ...

    def convert(
        self, arm: PilotArm, checkpoint: Path, checkpoint_sha256: str, workdir: Path
    ) -> dict[str, Any]: ...

    def gate(
        self, adapters: Mapping[PilotArm, Mapping[str, Any]], workdir: Path, limits: Limits
    ) -> dict[str, Any]: ...

    def serving(
        self,
        run_dir: Path,
        gate: Mapping[str, Any],
        adapters: Mapping[PilotArm, Mapping[str, Any]],
    ) -> AbstractContextManager[Server]: ...


class TrainingFailureError(RuntimeError):
    """A deterministic training failure (non-finite loss or update): the arm is unavailable."""


# --- worker side: one task per session ---------------------------------------------------


def checkpoint_metadata(archive: Path) -> dict[str, Any]:
    with tarfile.open(archive, "r:") as handle:
        member = handle.getmember("metadata.json")
        stream = handle.extractfile(member)
        if not member.isfile() or stream is None:
            raise ValueError("checkpoint metadata is not a regular member")
        value = json.loads(stream.read())
    if not isinstance(value, dict) or type(value.get("next_step")) is not int:
        raise ValueError("checkpoint metadata lacks a cursor")
    return value


def generation_count(run_dir: Path) -> int:
    root = run_dir / "generations"
    return sum(1 for _ in root.glob("*/*.json")) if root.exists() else 0


def execute_task(task: Mapping[str, Any], run_dir: Path, backend: Backend, limits: Limits) -> None:
    stage = task["stage"]
    if stage == "train":
        arm = PilotArm(task["arm"])
        output = run_dir / task["output"]
        events = output.with_suffix(".events.jsonl")
        resume = None if task["resume"] is None else (Path(task["resume"][0]), task["resume"][1])

        def emit(event: dict[str, Any]) -> None:
            fd = os.open(events, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, _canonical_line(event))
                os.fsync(fd)
            finally:
                os.close(fd)

        try:
            metrics = backend.train(
                arm,
                run_dir / "shards",
                output,
                resume=resume,
                # CLOCK_MONOTONIC is system-wide: the trainer stops itself, with its final
                # checkpoint, before the driver's hard kill at the same instant.
                deadline=float(task["deadline_monotonic"]),
                emit=emit,
                **({"stop_at": task["stop_at"]} if "stop_at" in task else {}),
            )
        except (FloatingPointError, TrainingFailureError) as exc:
            write_json(
                output.with_suffix(".failure.json"),
                {"kind": "training-failure", "error": f"{type(exc).__name__}: {exc}"},
            )
            return
        write_json(output.with_suffix(".result.json"), metrics)
    elif stage == "calibrate":
        write_json(run_dir / task["output"], backend.calibrate(limits))
    elif stage == "convert":
        arm = PilotArm(task["arm"])
        workdir = run_dir / task["output"]
        workdir.mkdir(mode=0o700, parents=True)
        receipt = backend.convert(
            arm, run_dir / task["checkpoint"], task["checkpoint_sha256"], workdir
        )
        write_json(workdir / "receipt.json", receipt)
    elif stage == "gate":
        workdir = run_dir / task["output"]
        workdir.mkdir(mode=0o700, parents=True)
        adapters = {PilotArm(key): value for key, value in task["adapters"].items()}
        write_json(workdir / "result.json", backend.gate(adapters, workdir, limits))
    elif stage == "generate":
        _generate(task, run_dir, backend, limits)
    else:
        raise ValueError(f"unknown stage {stage}")


def _generate(task: Mapping[str, Any], run_dir: Path, backend: Backend, limits: Limits) -> None:
    arm = PilotArm(task["arm"])
    cases = {case.task.id: case for case in backend.development_cases()}
    adapters = {PilotArm(key): value for key, value in task["adapters"].items()}
    directory = run_dir / "generations" / arm_slug(arm)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    pending = [case_id for case_id in task["cases"] if not (directory / f"{case_id}.json").exists()]
    while pending:
        with backend.serving(run_dir, task["gate"], adapters) as server:
            while pending:
                if generation_count(run_dir) >= limits.max_generations:
                    raise RuntimeError("the authorized development-generation cap is reached")
                case_id = pending[0]
                out = server.generate(
                    arm,
                    cases[case_id],
                    cap=limits.generation_cap_tokens,
                    deadline_seconds=limits.generation_deadline_seconds,
                )
                if out["finish_reason"] not in ("eos", "length", "deadline"):
                    raise ValueError("generation finish reason is outside the contract")
                if float(out["wall_seconds"]) > limits.generation_deadline_seconds:
                    out = {**out, "finish_reason": "deadline"}
                record = {
                    "run_id": task["run_id"],
                    "gate_sha256": task["gate_sha256"],
                    "arm": arm.value,
                    "case_id": case_id,
                    "cap_tokens": limits.generation_cap_tokens,
                    "deadline_seconds": limits.generation_deadline_seconds,
                    **{
                        key: out[key]
                        for key in (
                            "finish_reason",
                            "new_tokens",
                            "prompt_tokens",
                            "text",
                            "token_ids",
                            "wall_seconds",
                        )
                    },
                }
                if record["finish_reason"] == "deadline":
                    record["text"] = ""
                    record["token_ids"] = []
                write_json(directory / f"{case_id}.json", record)
                pending.pop(0)
                if record["finish_reason"] == "deadline":
                    # The server may still be decoding; restart it before the next case.
                    break


def worker_main(run_dir: Path, session: int) -> int:
    from projects.reason.pilot_run_backend import RealBackend

    task = read_json(run_dir / "sessions" / f"{session:05d}.task.json")
    config = read_json(run_dir / "config.json")
    limits = Limits(**config["limits"])
    if limits != PRODUCTION_LIMITS:
        raise RunRefusedError("real workers run only under the production limits")
    cpus = sorted(os.sched_getaffinity(0))[: limits.cpu_threads]
    os.sched_setaffinity(0, cpus)
    execute_task(task, run_dir, RealBackend.from_config(config), limits)
    return 0


class InProcessLauncher:
    """Run tasks in this process (tests and fake backends); no memory monitoring."""

    def __init__(self, run_dir: Path, backend: Backend, limits: Limits) -> None:
        self.run_dir, self.backend, self.limits = run_dir, backend, limits

    def run(
        self, task: Mapping[str, Any], *, hard_deadline: float | None, heartbeat: Path
    ) -> SessionOutcome:
        started = time.monotonic()
        cpu = time.process_time()
        try:
            execute_task(task, self.run_dir, self.backend, self.limits)
            status, code, detail = "exited", 0, None
        except Exception as exc:
            status, code, detail = "failed", 1, f"{type(exc).__name__}: {exc}"
        return SessionOutcome(
            status, code, time.monotonic() - started, time.process_time() - cpu, 0, None, detail
        )


# --- driver --------------------------------------------------------------------------------


def _outside_git(path: Path) -> None:
    resolved = path.resolve()
    if any((parent / ".git").exists() for parent in (resolved, *resolved.parents)):
        raise RunRefusedError("the run directory must remain outside Git")


class Driver:
    def __init__(
        self,
        run_dir: Path,
        backend: Backend,
        launcher: Launcher | None = None,
        *,
        limits: Limits = PRODUCTION_LIMITS,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        self.run_dir = run_dir
        self.backend = backend
        self.limits = limits
        self.launcher = launcher or MonitoredLauncher(run_dir, limits)
        self.config = {**(config or {}), "limits": asdict(limits)}
        self.cuda = self.config.get("device") == "cuda"
        if isinstance(self.launcher, MonitoredLauncher):
            self.launcher.cuda = self.cuda

    # -- setup ---------------------------------------------------------------------------

    def _open(self) -> None:
        _outside_git(self.run_dir.parent)
        if not self.run_dir.exists():
            self.run_dir.mkdir(mode=0o700)
        if (
            self.run_dir.is_symlink()
            or not self.run_dir.is_dir()
            or self.run_dir.stat().st_mode & 0o077
        ):
            raise RunRefusedError("run directory must be a private 0700 directory")
        for name in ("sessions", "train", "adapters", "gate", "generations", "analysis"):
            (self.run_dir / name).mkdir(mode=0o700, exist_ok=True)
        config_path = self.run_dir / "config.json"
        if config_path.exists():
            if read_json(config_path) != json.loads(_canonical_line(self.config)):
                raise RunRefusedError("run configuration differs from the recorded one")
        else:
            write_json(config_path, self.config)
        self.ledger = Ledger(self.run_dir / "ledger.jsonl", atomic=self.cuda)

    def run(self) -> dict[str, Any]:
        self._open()
        lock = os.open(self.run_dir / "lock", os.O_WRONLY | os.O_CREAT, 0o600)
        try:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RunRefusedError("another driver holds this run directory") from None
            self.ledger = Ledger(self.run_dir / "ledger.jsonl", atomic=self.cuda)
            self._reap()
            self._preflight()
            self._recover()
            self._verify_completed()
            try:
                if self.cuda:
                    self._calibrate()
                for arm in TRAINED_ARMS:
                    self._train(arm)
                for arm in TRAINED_ARMS:
                    self._convert(arm)
                self._gate()
                self._generate()
                report = self._analyze()
            except RunHaltedError as exc:
                return {"status": "halted", "reason": str(exc)}
            return {"status": "complete", "report_sha256": report}
        finally:
            os.close(lock)

    # -- sessions ------------------------------------------------------------------------

    def _session(
        self, stage: str, task: dict[str, Any], *, hard_deadline: float | None = None
    ) -> SessionOutcome:
        session = len(self.ledger.records)
        task = {**task, "stage": stage, "session": session, "run_id": self.run_id}
        write_json(self.run_dir / "sessions" / f"{session:05d}.task.json", task)
        self.ledger.append("session_start", session=session, task=task)
        heartbeat = self.run_dir / "sessions" / f"{session:05d}.heartbeat.json"
        try:
            outcome = self.launcher.run(task, hard_deadline=hard_deadline, heartbeat=heartbeat)
        except BaseException:
            self._close_interrupted(session, task)
            raise
        self.ledger.append(
            "session_end",
            session=session,
            stage=stage,
            arm=task.get("arm"),
            accounting_source="measured",
            **asdict(outcome),
        )
        self._ingest(task)
        return outcome

    def _open_sessions(self) -> list[dict[str, Any]]:
        ended = {record["session"] for record in self.ledger.of("session_end")}
        return [r for r in self.ledger.of("session_start") if r["session"] not in ended]

    def _heartbeat(self, session: int) -> dict[str, Any]:
        heartbeat = self.run_dir / "sessions" / f"{session:05d}.heartbeat.json"
        return json.loads(heartbeat.read_text()) if heartbeat.exists() else {}

    def _reap(self) -> None:
        """Kill what an interrupted driver left running (same boot only), before anything."""
        for record in self._open_sessions():
            beat = self._heartbeat(record["session"])
            if beat and beat.get("boot_id") == boot_id():
                kill_session(int(beat["session_id"]), stale=True)

    def _close_interrupted(self, session: int, task: Mapping[str, Any]) -> None:
        beat = self._heartbeat(session)
        if beat and beat.get("boot_id") == boot_id():
            kill_session(int(beat["session_id"]), stale=True)
        self.ledger.append(
            "session_end",
            session=session,
            stage=task["stage"],
            arm=task.get("arm"),
            status="interrupted",
            returncode=None,
            wall_seconds=float(beat.get("wall_seconds", 0.0)),
            cpu_seconds=float(beat.get("cpu_seconds", 0.0)),
            peak_tree_rss_bytes=int(beat.get("peak_tree_rss_bytes", 0)),
            min_available_bytes=beat.get("min_available_bytes"),
            detail="driver interrupted; accounting from the last heartbeat (a lower bound)",
            accounting_source="heartbeat" if beat else "none",
        )
        self._ingest(task)

    def _recover(self) -> None:
        ended = {record["session"] for record in self.ledger.of("session_end")}
        ingested = {record["session"] for record in self.ledger.of("session_ingested")}
        for record in self.ledger.of("session_start"):
            session = record["session"]
            if session not in ended:
                self._close_interrupted(session, record["task"])
            elif session not in ingested:
                self._ingest(record["task"])

    def _ingest(self, task: Mapping[str, Any]) -> None:
        stage = task["stage"]
        if stage == "train":
            self._ingest_train(task)
        elif stage == "calibrate":
            path = self.run_dir / task["output"]
            if path.is_file() and not self.ledger.of("cuda_probe", path=task["output"]):
                self.ledger.append(
                    "cuda_probe", path=task["output"], sha256=_sha(path.read_bytes())
                )
        elif stage == "convert":
            self._ingest_convert(task)
        elif stage == "gate":
            self._ingest_gate(task)
        elif stage == "generate":
            self._ingest_generations(PilotArm(task["arm"]))
        self.ledger.append("session_ingested", session=task["session"])

    # -- preflight and verification ------------------------------------------------------

    def _preflight(self) -> None:
        started, cpu = time.monotonic(), time.process_time()
        evidence = self.backend.preflight(self.run_dir, self.limits)
        if evidence.get("plan_sha256") != PLAN_SHA256:
            raise RunRefusedError("recomputed plan digest differs from the frozen plan")
        binding = {
            "version": RUN_VERSION,
            "plan_sha256": PLAN_SHA256,
            "curriculum": PILOT_VERSION,
            "experiment": EXPERIMENT_VERSION,
            "limits": asdict(self.limits),
            "production_limits": self.limits == PRODUCTION_LIMITS,
            **evidence,
        }
        binding = json.loads(_canonical_line(binding))
        bound = self.ledger.of("bind")
        if not bound:
            self.ledger.append("bind", binding=binding)
        elif bound[0]["binding"] != binding:
            changed = sorted(
                key
                for key in binding.keys() | bound[0]["binding"].keys()
                if binding.get(key) != bound[0]["binding"].get(key)
            )
            raise RunRefusedError(f"run binding differs from the ledger: {', '.join(changed)}")
        self.run_id = canonical_hash(self.ledger.of("bind")[0]["binding"])
        self.ledger.append(
            "preflight",
            run_id=self.run_id,
            wall_seconds=time.monotonic() - started,
            cpu_seconds=time.process_time() - cpu,
            peak_driver_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        )

    def _verify_completed(self) -> None:
        """Every recorded artifact must still have its recorded digest."""
        for record in self.ledger.of("checkpoint"):
            path = self.run_dir / record["path"]
            if not path.is_file() or digest(path) != record["sha256"]:
                raise RunRefusedError(f"checkpoint drifted: {record['path']}")
        for record in self.ledger.of("converted"):
            self._verify_adapter(record["receipt"])
        for record in self.ledger.of("cuda_probe"):
            if _sha((self.run_dir / record["path"]).read_bytes()) != record["sha256"]:
                raise RunRefusedError("CUDA calibration receipt drifted")
        for record in self.ledger.of("gate"):
            if _sha((self.run_dir / record["result"]).read_bytes()) != record["sha256"]:
                raise RunRefusedError("gate result drifted")
        for record in self.ledger.of("generation"):
            if _sha((self.run_dir / record["path"]).read_bytes()) != record["sha256"]:
                raise RunRefusedError(f"generation record drifted: {record['path']}")

    def _calibrate(self) -> None:
        if self.ledger.of("cuda_plan"):
            return
        if not self.ledger.of("cuda_probe"):
            outcome = self._session(
                "calibrate",
                {"output": f"sessions/{len(self.ledger.records):05d}.cuda.json"},
                hard_deadline=time.monotonic() + self.limits.generation_deadline_seconds + 120,
            )
            if outcome.status != "exited" or not self.ledger.of("cuda_probe"):
                raise RunHaltedError(f"CUDA inference calibration stopped: {outcome.status}")
        probe = read_json(self.run_dir / self.ledger.of("cuda_probe")[-1]["path"])
        if not probe["deadline_gate"]["passed"]:
            raise RunRefusedError("CUDA inference calibration failed the frozen deadline gate")
        estimates = {}
        for arm in TRAINED_ARMS:
            self._train(arm, stop_at=2)
            checkpoints = self.ledger.of("checkpoint", arm=arm.value)
            if not checkpoints or checkpoints[-1]["next_step"] != 2:
                raise RunHaltedError(f"CUDA calibration did not commit two updates for {arm.name}")
            checkpoint = checkpoints[-1]
            if not self.ledger.of("cuda_restore", arm=arm.value):
                self._train(arm, stop_at=2, verify_restore=True)
            restored = self.ledger.of("cuda_restore", arm=arm.value)
            if not restored:
                raise RunHaltedError(f"CUDA calibration could not verify recovery for {arm.name}")
            steps = {
                step["step"]: step["seconds"]
                for rec in self.ledger.of("train_steps", arm=arm.value)
                for step in rec["steps"]
            }
            if not {1, 2} <= steps.keys():
                raise RunRefusedError("CUDA calibration is missing completed update timings")
            metadata = checkpoint_metadata(self.run_dir / checkpoint["path"])
            estimate = self._train_wall(arm) + (self.limits.updates_per_arm - 2) * (
                metadata["step_bound_seconds"] + restored[-1]["checkpoint_seconds"]
            )
            if estimate >= self.limits.training_seconds_per_arm:
                raise RunRefusedError(f"calibrated plan exceeds the training limit for {arm.name}")
            estimates[arm.value] = {
                "updates_per_second": 2 / (steps[1] + steps[2]),
                "projected_training_seconds": estimate,
                "restoration": restored[-1],
            }
        self.ledger.append(
            "cuda_plan",
            training=estimates,
            inference=probe,
            generation_cap=self.limits.max_generations,
            projected_native_generation_seconds=self.limits.max_generations * probe["wall_seconds"],
        )

    # -- training ------------------------------------------------------------------------

    def _training_state(self, arm: PilotArm) -> str | None:
        if self.ledger.of("train_complete", arm=arm.value):
            return "complete"
        if self.ledger.of("train_unavailable", arm=arm.value):
            return "unavailable"
        return None

    def _train_wall(self, arm: PilotArm) -> float:
        return sum(
            float(record["wall_seconds"])
            for record in self.ledger.of("session_end", stage="train", arm=arm.value)
        )

    def _train(
        self, arm: PilotArm, *, stop_at: int | None = None, verify_restore: bool = False
    ) -> None:
        while self._training_state(arm) is None:
            remaining = self.limits.training_seconds_per_arm - self._train_wall(arm)
            checkpoints = self.ledger.of("checkpoint", arm=arm.value)
            last = checkpoints[-1] if checkpoints else None
            if stop_at is not None and last and last["next_step"] >= stop_at and not verify_restore:
                return
            if remaining <= 0:
                self.ledger.append(
                    "train_unavailable",
                    arm=arm.value,
                    reason="training deadline exhausted before 128 singleton updates",
                    last_checkpoint=last,
                )
                return
            session = len(self.ledger.records)
            output = f"train/{arm_slug(arm)}/s{session:05d}"
            (self.run_dir / output).parent.mkdir(mode=0o700, exist_ok=True)
            deadline = time.monotonic() + remaining
            task = {
                "arm": arm.value,
                "output": output,
                "remaining_seconds": remaining,
                "deadline_monotonic": deadline,
                "resume": None
                if last is None
                else [str(self.run_dir / last["path"]), last["sha256"]],
            }
            if stop_at is not None:
                task["stop_at"] = stop_at
            if verify_restore:
                task["verify_restore"] = True
            outcome = self._session("train", task, hard_deadline=deadline)
            if stop_at is not None:
                if outcome.status != "exited":
                    raise RunHaltedError(
                        f"training calibration {arm.name} stopped: {outcome.status}"
                    )
                return
            if outcome.status not in ("exited", "deadline-exceeded"):
                raise RunHaltedError(f"training {arm.name} stopped: {outcome.status}")
            if outcome.status == "exited" and self._training_state(arm) is None:
                # The trainer returns incomplete only when its deadline stops it.
                self.ledger.append(
                    "train_unavailable",
                    arm=arm.value,
                    reason="training deadline reached before 128 singleton updates",
                    last_checkpoint=next(
                        reversed(self.ledger.of("checkpoint", arm=arm.value)), None
                    ),
                )

    def _ingest_train(self, task: Mapping[str, Any]) -> None:
        arm = PilotArm(task["arm"])
        output = self.run_dir / task["output"]
        failure = output.with_suffix(".failure.json")
        result = output.with_suffix(".result.json")
        archive = output / "checkpoint.tar"
        events = output.with_suffix(".events.jsonl")
        steps = []
        if events.exists():
            for line in events.read_bytes().splitlines():
                with _suppress(ValueError):
                    event = json.loads(line)
                    steps.append(
                        {
                            key: event.get(key)
                            for key in (
                                "step",
                                "loss_per_target_token",
                                "seconds",
                                "supervised_tokens",
                                "input_tokens",
                            )
                        }
                    )
        if steps and not self.ledger.of("train_steps", output=task["output"]):
            self.ledger.append("train_steps", arm=arm.value, output=task["output"], steps=steps)
        if archive.is_file():
            sha = digest(archive)
            metadata = checkpoint_metadata(archive)
            relative = str(archive.relative_to(self.run_dir))
            if not self.ledger.of("checkpoint", path=relative, sha256=sha):
                self.ledger.append(
                    "checkpoint",
                    arm=arm.value,
                    path=relative,
                    sha256=sha,
                    next_step=metadata["next_step"],
                    completed=bool(metadata.get("completed")),
                )
        if failure.exists():
            if not self.ledger.of("train_unavailable", arm=arm.value):
                self.ledger.append(
                    "train_unavailable", arm=arm.value, reason=read_json(failure)["error"]
                )
            return
        if not result.exists():
            return
        metrics = read_json(result)
        if not archive.is_file() or metrics.get("checkpoint_sha256") != digest(archive):
            raise RunRefusedError(f"{arm.name} metrics do not bind the session checkpoint")
        if task.get("verify_restore") and not self.ledger.of("cuda_restore", arm=arm.value):
            prior = checkpoint_metadata(Path(task["resume"][0]))
            keys = ("adapter_fingerprint", "next_step", "identity", "loss_sum", "target_tokens")
            if metrics["steps_this_session"] != 0 or any(
                metrics[key] != prior[key] for key in keys
            ):
                raise RunRefusedError("calibration restore changed checkpoint identity or state")
            session = self.ledger.of("session_end", session=task["session"])[-1]
            self.ledger.append(
                "cuda_restore",
                arm=arm.value,
                wall_seconds=session["wall_seconds"],
                peak_gpu_allocated_bytes=metrics["peak_gpu_allocated_bytes"],
                checkpoint_seconds=metrics["checkpoint_seconds"],
                restore_seconds=metrics["restore_seconds"],
            )
        if metrics.get("completed") and not self.ledger.of("train_complete", arm=arm.value):
            expected = self.limits.updates_per_arm
            if (
                metrics.get("next_step") != expected
                or metrics.get("total_steps") != expected
                or metrics.get("example_exposures") != expected
                or metrics.get("optimizer_updates") != expected
            ):
                raise RunRefusedError(
                    f"{arm.name} completed without exactly {expected} singleton exposures "
                    "and updates"
                )
            self.ledger.append(
                "train_complete",
                arm=arm.value,
                checkpoint=str(archive.relative_to(self.run_dir)),
                checkpoint_sha256=digest(archive),
                metrics={
                    key: metrics.get(key)
                    for key in (
                        "next_step",
                        "total_steps",
                        "example_exposures",
                        "optimizer_updates",
                        "supervised_tokens",
                        "input_tokens",
                        "loss_sum",
                        "target_tokens",
                        "identity",
                        "adapter_fingerprint",
                        "initial_adapter_fingerprint",
                        "peak_gpu_allocated_bytes",
                        "peak_gpu_reserved_bytes",
                    )
                },
            )

    # -- conversion ----------------------------------------------------------------------

    def _convert(self, arm: PilotArm) -> None:
        if self._training_state(arm) != "complete" or self.ledger.of("converted", arm=arm.value):
            return
        complete = self.ledger.of("train_complete", arm=arm.value)[-1]
        session = len(self.ledger.records)
        task = {
            "arm": arm.value,
            "checkpoint": complete["checkpoint"],
            "checkpoint_sha256": complete["checkpoint_sha256"],
            "output": f"adapters/{arm_slug(arm)}/s{session:05d}",
        }
        outcome = self._session("convert", task)
        if not self.ledger.of("converted", arm=arm.value):
            raise RunHaltedError(f"conversion of {arm.name} stopped: {outcome.status}")

    def _verify_adapter(self, receipt: Mapping[str, Any]) -> None:
        files = {
            self.run_dir / receipt["peft"] / name: sha
            for name, sha in receipt.get("peft_sha256", {}).items()
        }
        if "gguf" in receipt:
            files[self.run_dir / receipt["gguf"]] = receipt["gguf_sha256"]
        if not files or any(
            not path.is_file() or digest(path) != sha for path, sha in files.items()
        ):
            raise RunRefusedError("adapter artifacts drifted from their receipt")

    def _ingest_convert(self, task: Mapping[str, Any]) -> None:
        receipt_path = self.run_dir / task["output"] / "receipt.json"
        if not receipt_path.exists() or self.ledger.of("converted", arm=task["arm"]):
            return
        receipt = read_json(receipt_path)
        self._verify_adapter(receipt)
        if receipt.get("checkpoint_sha256") != task["checkpoint_sha256"]:
            raise RunRefusedError("conversion receipt does not bind the trained checkpoint")
        self.ledger.append("converted", arm=task["arm"], receipt=receipt)

    # -- gate ----------------------------------------------------------------------------

    def _adapters(self) -> dict[PilotArm, dict[str, Any]]:
        return {
            PilotArm(record["arm"]): record["receipt"] for record in self.ledger.of("converted")
        }

    def _gate(self) -> None:
        if self.ledger.of("gate"):
            return
        session = len(self.ledger.records)
        task = {
            "output": f"gate/s{session:05d}",
            "adapters": {arm.value: receipt for arm, receipt in self._adapters().items()},
        }
        outcome = self._session("gate", task)
        if not self.ledger.of("gate"):
            raise RunHaltedError(f"serving gate stopped: {outcome.status}")

    def _ingest_gate(self, task: Mapping[str, Any]) -> None:
        path = self.run_dir / task["output"] / "result.json"
        if not path.exists() or self.ledger.of("gate"):
            return
        result = read_json(path)
        arms = result.get("arms")
        expected = {PilotArm.A.value, *task["adapters"]}
        if not isinstance(arms, dict) or set(arms) != expected:
            raise RunRefusedError("gate result does not cover exactly the gated arms")
        if any(type(item.get("passed")) is not bool for item in arms.values()):
            raise RunRefusedError("gate verdicts must be booleans")
        runtime = result.get("evaluation_runtime", "q8_0")
        self.ledger.append(
            "gate",
            result=str(path.relative_to(self.run_dir)),
            sha256=_sha(path.read_bytes()),
            verdicts={arm: item["passed"] for arm, item in sorted(arms.items())},
            dispositions={
                arm: f"free generation on the gated {runtime} runtime"
                if item["passed"]
                else "gate failed: no accelerated free generation; no substitute runtime"
                for arm, item in sorted(arms.items())
            },
        )

    # -- generation ----------------------------------------------------------------------

    def _eligible(self) -> list[PilotArm]:
        verdicts = self.ledger.of("gate")[-1]["verdicts"]
        return [arm for arm in PilotArm if verdicts.get(arm.value) is True]

    def _generate(self) -> None:
        cases = self.backend.development_cases()
        eligible = self._eligible()
        if len(eligible) * len(cases) > self.limits.max_generations:
            raise RunRefusedError("planned generations exceed the authorized cap")
        gate = self.ledger.of("gate")[-1]
        for arm in eligible:
            self._ingest_generations(arm)
            done = {record["case_id"] for record in self.ledger.of("generation", arm=arm.value)}
            remaining = [case.task.id for case in cases if case.task.id not in done]
            if not remaining:
                continue
            task = {
                "arm": arm.value,
                "cases": remaining,
                "gate": read_json(self.run_dir / gate["result"]),
                "gate_sha256": gate["sha256"],
                "adapters": {a.value: receipt for a, receipt in self._adapters().items()},
            }
            outcome = self._session("generate", task)
            done = {record["case_id"] for record in self.ledger.of("generation", arm=arm.value)}
            if outcome.status != "exited" or any(case_id not in done for case_id in remaining):
                raise RunHaltedError(f"generation for {arm.name} stopped: {outcome.status}")

    def _ingest_generations(self, arm: PilotArm) -> None:
        directory = self.run_dir / "generations" / arm_slug(arm)
        if not directory.exists():
            return
        gate = self.ledger.of("gate")[-1]
        known = {record["case_id"] for record in self.ledger.of("generation", arm=arm.value)}
        inventory = {case.task.id for case in self.backend.development_cases()}
        for path in sorted(directory.glob("*.json")):
            record = read_json(path)
            case_id = path.stem
            if case_id in known:
                continue
            if (
                record.get("run_id") != self.run_id
                or record.get("gate_sha256") != gate["sha256"]
                or record.get("arm") != arm.value
                or record.get("case_id") != case_id
                or case_id not in inventory
                or record.get("finish_reason") not in ("eos", "length", "deadline")
            ):
                raise RunRefusedError(f"generation record does not bind this run: {path.name}")
            self.ledger.append(
                "generation",
                arm=arm.value,
                case_id=case_id,
                path=str(path.relative_to(self.run_dir)),
                sha256=_sha(path.read_bytes()),
                finish_reason=record["finish_reason"],
                new_tokens=record["new_tokens"],
                wall_seconds=record["wall_seconds"],
            )
        if len(self.ledger.of("generation")) > self.limits.max_generations:
            raise RunRefusedError("recorded generations exceed the authorized cap")

    # -- analysis ------------------------------------------------------------------------

    def unavailable(self) -> dict[PilotArm, str]:
        out: dict[PilotArm, str] = {}
        for arm in TRAINED_ARMS:
            records = self.ledger.of("train_unavailable", arm=arm.value)
            if records:
                out[arm] = f"training unavailable: {records[-1]['reason']}"
        gates = self.ledger.of("gate")
        if gates:
            for arm in PilotArm:
                if arm not in out and gates[-1]["verdicts"].get(arm.value) is False:
                    out[arm] = "failed the frozen Q8_0 serving gate (frozen disposition)"
        return out

    def accounting(self) -> dict[str, Any]:
        stages: dict[str, dict[str, Any]] = {}
        for record in self.ledger.of("session_end"):
            key = record["stage"] + ("" if record["arm"] is None else f"/{record['arm']}")
            item = stages.setdefault(
                key,
                {
                    "sessions": 0,
                    "wall_seconds": 0.0,
                    "cpu_seconds": 0.0,
                    "peak_tree_rss_bytes": 0,
                    "outcomes": {},
                },
            )
            item["sessions"] += 1
            item["wall_seconds"] = round(item["wall_seconds"] + record["wall_seconds"], 3)
            item["cpu_seconds"] = round(item["cpu_seconds"] + record["cpu_seconds"], 3)
            item["peak_tree_rss_bytes"] = max(
                item["peak_tree_rss_bytes"], record["peak_tree_rss_bytes"]
            )
            item["outcomes"][record["status"]] = item["outcomes"].get(record["status"], 0) + 1
        preflights = self.ledger.of("preflight")
        stages["preflight"] = {
            "sessions": len(preflights),
            "wall_seconds": round(sum(r["wall_seconds"] for r in preflights), 3),
            "cpu_seconds": round(sum(r["cpu_seconds"] for r in preflights), 3),
            "peak_tree_rss_bytes": max((r["peak_driver_rss_bytes"] for r in preflights), default=0),
            "outcomes": {"in-driver": len(preflights)},
        }
        return {
            "stages": dict(sorted(stages.items())),
            "total_wall_seconds": round(sum(v["wall_seconds"] for v in stages.values()), 3),
            "total_cpu_seconds": round(sum(v["cpu_seconds"] for v in stages.values()), 3),
            "peak_tree_rss_bytes": max(
                (v["peak_tree_rss_bytes"] for v in stages.values()), default=0
            ),
            "memory_budget_bytes": self.limits.memory_budget_bytes,
            "rss_stop_bytes": self.limits.rss_stop_bytes,
            "memory_stops": sum(
                v["outcomes"].get("memory-budget-exceeded", 0) for v in stages.values()
            ),
            "generations": len(self.ledger.of("generation")),
            "generation_cap": self.limits.max_generations,
        }

    def training_summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        baseline: int | None = None
        complete = {PilotArm(record["arm"]): record for record in self.ledger.of("train_complete")}
        if PilotArm.B in complete:
            baseline = complete[PilotArm.B]["metrics"]["supervised_tokens"]
        for arm in TRAINED_ARMS:
            steps: dict[int, dict[str, Any]] = {}
            for record in self.ledger.of("train_steps", arm=arm.value):
                for step in record["steps"]:
                    steps[int(step["step"])] = step  # a resumed repeat supersedes
            losses = [steps[key]["loss_per_target_token"] for key in sorted(steps)]
            blocks = [
                round(sum(losses[i : i + 16]) / len(losses[i : i + 16]), 6)
                for i in range(0, len(losses), 16)
            ]
            item: dict[str, Any] = {
                "status": self._training_state(arm) or "incomplete",
                "loss_per_target_token_by_16_updates": blocks,
                "first_loss": losses[0] if losses else None,
                "last_loss": losses[-1] if losses else None,
                "update_seconds_total": round(
                    sum(float(step["seconds"] or 0) for step in steps.values()), 3
                ),
            }
            if arm in complete:
                metrics = complete[arm]["metrics"]
                item["metrics"] = {
                    key: metrics[key]
                    for key in (
                        "example_exposures",
                        "optimizer_updates",
                        "supervised_tokens",
                        "input_tokens",
                    )
                }
                if metrics.get("target_tokens"):
                    item["loss_per_supervised_token"] = (
                        metrics["loss_sum"] / metrics["target_tokens"]
                    )
                item["peak_gpu_allocated_bytes"] = metrics.get("peak_gpu_allocated_bytes")
                item["peak_gpu_reserved_bytes"] = metrics.get("peak_gpu_reserved_bytes")
                item["supervised_to_input_ratio"] = round(
                    metrics["supervised_tokens"] / metrics["input_tokens"], 6
                )
                item["supervised_ratio_to_B"] = (
                    None if baseline is None else round(metrics["supervised_tokens"] / baseline, 6)
                )
            out[arm.value] = item
        return out

    def _analyze(self) -> str:
        from projects.reason.pilot_analysis import analyze, render_markdown, report_bytes

        started, cpu = time.monotonic(), time.process_time()
        cases = self.backend.development_cases()
        generations: dict[PilotArm, dict[str, dict[str, Any]]] = {}
        for arm in self._eligible():
            generations[arm] = {
                record["case_id"]: read_json(self.run_dir / record["path"])
                for record in self.ledger.of("generation", arm=arm.value)
            }
        gate_record = self.ledger.of("gate")[-1]
        gate_result = read_json(self.run_dir / gate_record["result"])
        gate = {
            arm: {
                "passed": item["passed"],
                "disposition": gate_record["dispositions"][arm],
                "checks": item.get("checks"),
                "development_loss": item.get("development_loss"),
            }
            for arm, item in sorted(gate_result["arms"].items())
        }
        prior = self.ledger.of("analysis")
        report = analyze(
            cases,
            generations,
            self.unavailable(),
            gate=gate,
            training=self.training_summary(),
            accounting=self.accounting() if not prior else prior[-1]["accounting"],
            run={
                "run_id": self.run_id,
                "plan_sha256": PLAN_SHA256,
                "curriculum": PILOT_VERSION,
                "evaluation_runtime": gate_result.get("evaluation_runtime", "q8_0"),
                **(
                    {
                        "reserve_isolation": self.ledger.of("bind")[0]["binding"].get(
                            "reserve_isolation"
                        ),
                        "cuda_calibration": self.ledger.of("cuda_plan")[-1],
                    }
                    if self.cuda
                    else {}
                ),
            },
        )
        raw = report_bytes(report)
        markdown = render_markdown(report).encode()
        if prior:
            if _sha(raw) != prior[-1]["report_sha256"]:
                raise RunRefusedError("the analysis is not reproducible from the ledger")
            return str(prior[-1]["report_sha256"])
        publish(self.run_dir / "analysis" / "report.json", raw)
        publish(self.run_dir / "analysis" / "report.md", markdown)
        self.ledger.append(
            "analysis",
            report_sha256=_sha(raw),
            markdown_sha256=_sha(markdown),
            accounting=report["accounting"],
            wall_seconds=time.monotonic() - started,
            cpu_seconds=time.process_time() - cpu,
        )
        return _sha(raw)


# --- CLI ------------------------------------------------------------------------------------


def _stop(signum: int, _frame: Any) -> None:
    raise KeyboardInterrupt(f"signal {signum}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--run-dir", type=Path, required=True)
    run.add_argument("--snapshot", type=Path, required=True)
    run.add_argument("--gguf", type=Path)
    run.add_argument("--llama-source", type=Path)
    run.add_argument("--llama-binary", type=Path)
    run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run.add_argument("--grants", type=Path)
    run.add_argument("--rehearsal", type=Path)
    run.add_argument("--isolation-evidence", type=Path)
    worker = commands.add_parser("worker")
    worker.add_argument("run_dir", type=Path)
    worker.add_argument("session", type=int)
    args = parser.parse_args(argv)
    if args.command == "worker":
        try:
            return worker_main(args.run_dir, args.session)
        except Exception:
            traceback.print_exc()
            return 1
    from projects.reason.pilot_run_backend import RealBackend, RunConfig

    signal.signal(signal.SIGTERM, _stop)
    quantized = any((args.gguf, args.llama_source, args.llama_binary))
    if (quantized or args.device == "cpu") and not all(
        (args.gguf, args.llama_source, args.llama_binary)
    ):
        parser.error("Q8_0 requires --gguf, --llama-source and --llama-binary together")
    if args.device == "cpu" and not args.isolation_evidence:
        parser.error("CPU requires --isolation-evidence")
    if args.device == "cuda" and not args.rehearsal:
        parser.error("CUDA requires --rehearsal")
    config = RunConfig(
        snapshot=args.snapshot.resolve(),
        gguf=args.gguf.resolve() if args.gguf else Path("/dev/null"),
        llama_source=args.llama_source.resolve() if args.llama_source else Path("/dev/null"),
        llama_binary=args.llama_binary.resolve() if args.llama_binary else Path("/dev/null"),
        isolation_evidence=args.isolation_evidence.resolve() if args.isolation_evidence else None,
        interpreter=Path(sys.executable),
        device=args.device,
        quantized=quantized,
        grants=args.grants.resolve() if args.grants else None,
        rehearsal=args.rehearsal.resolve() if args.rehearsal else None,
    )
    backend = RealBackend(config)
    try:
        outcome = Driver(args.run_dir.resolve(), backend, config=config.as_json()).run()
    except (RunRefusedError, PermissionError, ValueError) as exc:
        sys.stdout.write(json.dumps({"status": "refused", "reason": str(exc)}) + "\n")
        return 1
    sys.stdout.write(json.dumps(outcome, sort_keys=True) + "\n")
    return 0 if outcome["status"] == "complete" else 3


if __name__ == "__main__":
    raise SystemExit(main())
