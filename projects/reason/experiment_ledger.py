"""Durable storage for one frozen Reason case-by-treatment matrix."""

from __future__ import annotations

import fcntl
import os
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

from dynamislm.serialization import canonical_bytes, canonical_hash, from_canonical_json
from projects.reason.experiment_plan import ROOT, Plan, load_plan
from projects.reason.supervision import _digest, _outside_repository

_SCHEMA = """
CREATE TABLE manifest (sha256 TEXT NOT NULL PRIMARY KEY);
CREATE TABLE sessions (
    id INTEGER PRIMARY KEY, reserved REAL NOT NULL CHECK (reserved > 0),
    disposition TEXT CHECK (disposition IN ('closed','interrupted')),
    charged REAL CHECK (charged >= 0),
    engine_load REAL CHECK (engine_load >= 0),
    close_sha256 TEXT,
    CHECK ((disposition IS NULL) = (charged IS NULL)),
    CHECK ((disposition IS 'closed') = (close_sha256 IS NOT NULL)),
    CHECK (disposition != 'interrupted' OR charged = reserved)
);
CREATE TABLE attempts (
    slot INTEGER PRIMARY KEY, session INTEGER NOT NULL REFERENCES sessions,
    disposition TEXT CHECK (disposition IN ('completed','interrupted')),
    record BLOB
);
CREATE TABLE dispatches (
    slot INTEGER NOT NULL REFERENCES attempts, turn INTEGER NOT NULL CHECK (turn >= 1),
    request BLOB NOT NULL, completion BLOB, PRIMARY KEY(slot, turn)
);
"""


@dataclass(frozen=True, slots=True)
class SessionClose:
    manifest: str
    session: int
    elapsed_seconds: float
    engine_load_seconds: float | None


def publish(path: Path, raw: bytes) -> None:
    """Publish exact bytes once, including when concurrent readers are present."""
    if path.is_symlink():
        raise ValueError("experiment artifact must be a regular file")
    fd, pending = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(pending, path)
        except FileExistsError:
            if read_bytes(path) != raw:
                raise ValueError(f"immutable experiment artifact differs: {path.name}") from None
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        os.unlink(pending)


def read_bytes(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected regular experiment artifact: {path.name}")
    return path.read_bytes()


def init(root: Path, plan: Plan) -> str:
    _outside_repository(root, ROOT)
    root.mkdir(mode=0o700)
    (root / "session-receipts").mkdir(mode=0o700)
    raw = canonical_bytes(plan)
    manifest = _digest(raw)
    with closing(sqlite3.connect(root / "ledger.sqlite3")) as db, db:
        (root / "ledger.sqlite3").chmod(0o600)
        db.executescript(_SCHEMA)
        db.execute("INSERT INTO manifest VALUES (?)", (manifest,))
    publish(root / "experiment.json", raw)
    return manifest


@contextmanager
def open_ledger(root: Path, expected: str) -> Iterator[tuple[Plan, sqlite3.Connection]]:
    _outside_repository(root, ROOT)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("expected a private experiment directory")
    fd = os.open(root / "lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("experiment is already open in another process") from None
        plan = load_plan(read_bytes(root / "experiment.json"), expected)
        ledger = root / "ledger.sqlite3"
        if ledger.is_symlink() or not ledger.is_file():
            raise ValueError("expected regular Reason ledger")
        with closing(
            sqlite3.connect(f"{ledger.resolve().as_uri()}?mode=rw", uri=True, isolation_level=None)
        ) as db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=FULL")
            if db.execute("SELECT sha256 FROM manifest").fetchall() != [(expected,)]:
                raise ValueError("ledger is bound to a different manifest")
            if (
                db.execute(
                    "SELECT id FROM sessions WHERE reserved != ? LIMIT 1", (plan.session_seconds,)
                ).fetchone()
                is not None
            ):
                raise ValueError("generation session reservation differs from the frozen manifest")
            session_closes(root, db, expected)
            yield plan, db
    finally:
        os.close(fd)


def session_closes(
    root: Path, db: sqlite3.Connection, expected: str
) -> dict[int, tuple[SessionClose, str]]:
    directory = root / "session-receipts"
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("expected immutable session close receipts")
    rows = {
        f"{row[0]:08}.json": row
        for row in db.execute(
            "SELECT id,disposition,charged,engine_load,close_sha256 FROM sessions"
        )
    }
    receipts = {}
    seen = set()
    for path in sorted(directory.iterdir()):
        if path.name.startswith(".pending-"):
            continue
        if path.name not in rows:
            raise ValueError("session close receipt has no reserved session")
        session, disposition, charged, load, digest = rows[path.name]
        raw = read_bytes(path)
        close = from_canonical_json(raw.decode(), SessionClose)
        if (
            canonical_bytes(close) != raw
            or (close.manifest, close.session, close.engine_load_seconds)
            != (expected, session, load)
            or not isfinite(close.elapsed_seconds)
            or close.elapsed_seconds < 0
            or (load is not None and load > close.elapsed_seconds)
            or disposition == "interrupted"
            or (
                disposition == "closed"
                and (charged, digest) != (close.elapsed_seconds, _digest(raw))
            )
        ):
            raise ValueError("session close receipt differs from durable accounting")
        seen.add(path.name)
        receipts[session] = (close, _digest(raw))
    if any(
        disposition == "closed" and name not in seen
        for name, (_, disposition, _, _, _) in rows.items()
    ):
        raise ValueError("closed session lacks its immutable timing receipt")
    return receipts


def _settle_closed(db: sqlite3.Connection, close: SessionClose, digest: str) -> None:
    db.execute(
        "UPDATE attempts SET disposition='interrupted' WHERE session=? AND disposition IS NULL",
        (close.session,),
    )
    db.execute(
        "UPDATE sessions SET disposition='closed',charged=?,close_sha256=? WHERE id=?",
        (close.elapsed_seconds, digest, close.session),
    )


def close_session(
    root: Path, db: sqlite3.Connection, expected: str, session: int, elapsed: float
) -> None:
    load = db.execute("SELECT engine_load FROM sessions WHERE id=?", (session,)).fetchone()[0]
    close = SessionClose(expected, session, elapsed, load)
    raw = canonical_bytes(close)
    publish(root / "session-receipts" / f"{session:08}.json", raw)
    db.execute("BEGIN IMMEDIATE")
    try:
        _settle_closed(db, close, _digest(raw))
    except BaseException:
        db.rollback()
        raise
    db.commit()


def reconcile(db: sqlite3.Connection, closes: dict[int, tuple[SessionClose, str]]) -> None:
    """Keep interrupted slots and reservations as charged outcomes, never dispatch them twice."""
    db.execute("BEGIN IMMEDIATE")
    try:
        for (key,) in db.execute("SELECT id FROM sessions WHERE disposition IS NULL").fetchall():
            if key in closes:
                _settle_closed(db, *closes[key])
        db.execute("UPDATE attempts SET disposition='interrupted' WHERE disposition IS NULL")
        db.execute(
            "UPDATE sessions SET disposition='interrupted', charged=reserved "
            "WHERE disposition IS NULL"
        )
    except BaseException:
        db.rollback()
        raise
    db.commit()


def inventory(db: sqlite3.Connection) -> tuple[tuple[str, tuple[tuple[object, ...], ...]], ...]:
    """Hash the logical ledger so page layout and SQLite metadata do not affect replay."""
    tables: tuple[tuple[str, str], ...] = (
        ("sessions", "SELECT * FROM sessions ORDER BY id"),
        ("attempts", "SELECT * FROM attempts ORDER BY slot"),
        ("dispatches", "SELECT * FROM dispatches ORDER BY slot, turn"),
    )
    return tuple(
        (
            table,
            tuple(
                tuple(_digest(value) if isinstance(value, bytes) else value for value in row)
                for row in db.execute(sql)
            ),
        )
        for table, sql in tables
    )


def snapshot(db: sqlite3.Connection) -> str:
    return canonical_hash(inventory(db))


def resource_use(db: sqlite3.Connection) -> dict[str, Any]:
    spent, interrupted, engine_load = db.execute(
        "SELECT coalesce(sum(charged),0), count(CASE WHEN disposition='interrupted' THEN 1 END), "
        "coalesce(sum(engine_load),0) "
        "FROM sessions"
    ).fetchone()
    calls, unknown = db.execute(
        "SELECT count(*), count(CASE WHEN completion IS NULL THEN 1 END) FROM dispatches"
    ).fetchone()
    return {
        "wall_seconds_charged": spent,
        "engine_load_seconds_observed": engine_load,
        "interrupted_sessions": interrupted,
        "generation_dispatches_charged": calls,
        "dispatches_without_completion": unknown,
    }
