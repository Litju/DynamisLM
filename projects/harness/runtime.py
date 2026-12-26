"""Where a stage runs. A runtime reports what happened; it never decides that a stage succeeded."""

from __future__ import annotations

import io
import subprocess
import sys
import tarfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from projects.harness.ledger import safe_name


@dataclass(frozen=True, slots=True)
class Allocation:
    hardware: str
    rate: float
    balance: float | None = None


@dataclass(frozen=True, slots=True)
class Exit:
    """``returncode`` is None when the end of the worker was not observed."""

    returncode: int | None
    reason: str


class Runtime(Protocol):
    # Whether opening it can cost compute units. The runner treats a missing value as True.
    bills: bool

    def open(self, session: str, hold_seconds: float) -> Allocation: ...

    def run(
        self, session: str, slot: str, module: str, payload: bytes, live: Path, deadline: float
    ) -> Exit: ...

    def close(self, session: str) -> bool:
        """Release the hardware. True only when its absence was verified."""

    def settled(self) -> float | None:
        """The account balance after release, if this runtime bills units."""


def pack(files: Mapping[str, bytes]) -> bytes:
    """A deterministic archive: equal inputs give equal bytes and one digest."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, raw in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))
    return buffer.getvalue()


class LocalRuntime:
    """Run ``python -m MODULE run DIRECTORY`` from the unpacked payload in a CPU subprocess.

    The worker sees only the payload, as it would on a remote machine, so a source that was not
    packed fails here and not after a GPU has been allocated. Installed packages are hidden for the
    same reason: this repository is itself installed. Set ``packages`` for a worker that needs
    torch, and then only sources outside ``src`` are proved to be packed.
    """

    bills = False

    def __init__(self, work: Path, python: str = sys.executable, *, packages: bool = False) -> None:
        self.work, self.python = work, python
        self.options = [] if packages else ["-S"]
        self.active: set[str] = set()

    def open(self, session: str, hold_seconds: float) -> Allocation:
        (self.work / safe_name(session)).mkdir(mode=0o700, parents=True)
        self.active.add(session)
        return Allocation("cpu", 0.0)

    def run(
        self, session: str, slot: str, module: str, payload: bytes, live: Path, deadline: float
    ) -> Exit:
        directory = self.work / session / safe_name(slot)
        directory.mkdir(mode=0o700)
        with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
            archive.extractall(directory, filter="data")
        output = directory / "output"
        output.mkdir()
        environment = {"PATH": "/usr/bin:/bin", "PYTHONUNBUFFERED": "1", "HOME": str(directory)}
        with (output / "worker.log").open("wb") as log:
            process = subprocess.Popen(
                [self.python, *self.options, "-m", module, "run", str(directory)],
                cwd=directory,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                code: int | None = process.wait(timeout=max(0.1, deadline - time.monotonic()))
                reason = "exited"
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                code, reason = None, "deadline"
            except BaseException:
                process.kill()
                process.wait()
                raise
        for path in sorted(output.iterdir()):
            if path.is_file() and not path.is_symlink():
                (live / safe_name(path.name)).write_bytes(path.read_bytes())
        return Exit(code, reason)

    def close(self, session: str) -> bool:
        self.active.discard(session)
        return True

    def settled(self) -> Any:
        return None
