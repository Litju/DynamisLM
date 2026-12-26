"""One append-only, hash-chained ledger for an experiment.

The line format is the one the Reason and Science campaigns already use, so their ledgers open
here unchanged. This module adds the rules every campaign rebuilt for itself: an attempt is
recorded before it starts, an interrupted attempt is never hidden or silently repeated, and an
allocation whose end is unknown is charged in full.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

GENESIS = "genesis"
OUTCOMES = ("COMPLETED", "FAILED", "INVALID", "INTERRUPTED")
_NAME = re.compile(r"[A-Za-z0-9][\w.-]*")


class LedgerError(ValueError):
    """The ledger, an artifact or a requested transition breaks a rule."""


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def _line(record: dict[str, Any]) -> bytes:
    return (
        json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def safe_name(name: str) -> str:
    if not _NAME.fullmatch(name):
        raise LedgerError(f"unsafe name {name!r}")
    return name


def publish(path: Path, raw: bytes) -> None:
    """Write exact bytes once. A second write must carry the same bytes."""
    if path.is_symlink():
        raise LedgerError(f"{path.name} must be a regular file")
    descriptor, pending = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(pending, path)
        except FileExistsError:
            if path.read_bytes() != raw:
                raise LedgerError(f"{path.name} is immutable and already differs") from None
    finally:
        os.unlink(pending)


@contextmanager
def exclusive(root: Path) -> Iterator[None]:
    """One controller per experiment."""
    descriptor = os.open(root / ".lock", os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise LedgerError("another controller has this experiment open") from None
        yield
    finally:
        os.close(descriptor)


class Ledger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.records: list[dict[str, Any]] = []
        self.head = GENESIS
        raw = path.read_bytes() if path.exists() else b""
        if raw and not raw.endswith(b"\n"):
            raise LedgerError("the ledger ends in a torn line; inspect it before resuming")
        for number, line in enumerate(raw.splitlines(keepends=True)):
            try:
                record = json.loads(line)
            except ValueError:
                record = None
            if (
                not isinstance(record, dict)
                or record.get("seq") != number
                or record.get("prev") != self.head
                or _line(record) != line
            ):
                raise LedgerError(f"the ledger chain is broken at line {number}")
            self.records.append(record)
            self.head = f"sha256:{sha256(line)}"

    def append(self, kind: str, **fields: Any) -> dict[str, Any]:
        record = {"seq": len(self.records), "prev": self.head, "kind": kind, **fields}
        line = _line(record)
        descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            if os.write(descriptor, line) != len(line):
                raise OSError("short ledger write")
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        self.records.append(record)
        self.head = f"sha256:{sha256(line)}"
        return record

    def of(self, kind: str, **match: Any) -> list[dict[str, Any]]:
        return [
            r
            for r in self.records
            if r["kind"] == kind and all(r.get(k) == v for k, v in match.items())
        ]

    # ------------------------------------------------------------ attempts

    def outcome(self, slot: str) -> str | None:
        """The state of the latest attempt: None if never tried, OPEN if it has no end."""
        attempts = self.of("attempt", slot=slot)
        if not attempts:
            return None
        ended = self.of("attempt_ended", slot=slot, attempt=attempts[-1]["attempt"])
        return str(ended[0]["outcome"]) if ended else "OPEN"

    def begin(self, slot: str, payload_sha256: str, session: str, limit: int) -> int:
        """Record the attempt before anything is sent."""
        state, number = self.outcome(slot), len(self.of("attempt", slot=slot))
        if state == "COMPLETED":
            raise LedgerError(f"{slot} is complete and cannot be repeated")
        if state == "OPEN":
            raise LedgerError(f"{slot} has an attempt with no recorded end; reconcile it first")
        if number >= limit:
            raise LedgerError(f"{slot} used all {limit} attempts")
        self.append(
            "attempt",
            slot=safe_name(slot),
            attempt=number,
            payload_sha256=payload_sha256,
            session=session,
        )
        return number

    def end(self, slot: str, attempt: int, outcome: str, **detail: Any) -> None:
        if outcome not in OUTCOMES:
            raise LedgerError(f"unknown outcome {outcome!r}")
        if not self.of("attempt", slot=slot, attempt=attempt) or self.of(
            "attempt_ended", slot=slot, attempt=attempt
        ):
            raise LedgerError(f"{slot} attempt {attempt} is not open")
        self.append("attempt_ended", slot=slot, attempt=attempt, outcome=outcome, **detail)

    def open_attempts(self) -> list[dict[str, Any]]:
        return [
            a
            for a in self.of("attempt")
            if not self.of("attempt_ended", slot=a["slot"], attempt=a["attempt"])
        ]

    # ------------------------------------------------------------ artifacts

    def register(self, directory: Path, slot: str, attempt: int, name: str) -> None:
        raw = (directory / safe_name(name)).read_bytes()
        if not self.of("artifact", slot=slot, attempt=attempt, name=name):
            self.append("artifact", slot=slot, attempt=attempt, name=name, sha256=sha256(raw))

    def artifact(self, root: Path, slot: str, name: str) -> bytes:
        """Bytes of one output of the completed attempt, only if they match the ledger."""
        done = self.of("attempt_ended", slot=slot, outcome="COMPLETED")
        if len(done) != 1:
            raise LedgerError(f"{slot} has no completed attempt")
        attempt = done[0]["attempt"]
        (record,) = self.of("artifact", slot=slot, attempt=attempt, name=name) or (None,)
        path = root / f"{slot}.{attempt}" / safe_name(name)
        if record is None or path.is_symlink() or not path.is_file():
            raise LedgerError(f"unregistered or missing artifact {slot}/{name}")
        raw = path.read_bytes()
        if sha256(raw) != record["sha256"]:
            raise LedgerError(f"artifact {slot}/{name} differs from the ledger")
        return raw

    # ------------------------------------------------------------ compute

    def spent(self) -> dict[str, float]:
        """Charge the larger of metered and settled units. An open allocation costs its hold."""
        seconds = units = 0.0
        allocations = self.of("allocation")
        for allocation in allocations:
            released = self.of("released", session=allocation["session"])
            # Later proof of release never lowers what an earlier record already charged.
            certain = bool(released) and all(r["verified"] for r in released)
            elapsed = max((r["elapsed_seconds"] for r in released), default=0.0)
            held = elapsed if certain else max(elapsed, allocation["hold_seconds"])
            rate = max(r["rate"] for r in released) if certain else allocation["max_rate"]
            settled = max((r.get("settled_units") or 0.0 for r in released), default=0.0)
            seconds += held
            units += max(held * rate / 3600, settled)
        return {"allocations": len(allocations), "seconds": seconds, "units": units}

    def unreleased(self) -> list[str]:
        """Sessions that may still be running."""
        return [
            a["session"]
            for a in self.of("allocation")
            if not any(r["verified"] for r in self.of("released", session=a["session"]))
        ]
