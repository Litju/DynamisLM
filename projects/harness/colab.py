"""The Colab T4 as a harness runtime, through the reviewed RES-960 transport.

The transport, watchdog and teardown keep their historical modules, because sealed campaigns
replay against those exact bytes. This adapter only gives them the ``Runtime`` interface. It is
the one place in the harness that knows a provider. Opening it allocates a billed GPU, so the
runner opens it only if the charter has a GPU stage and records the owner's authorization for
at least this budget.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from projects.harness.ledger import Ledger, sha256
from projects.harness.runtime import Allocation, Exit

# The worker module must offer ``start(directory)``, and its payload must contain this probe.
PROBE = "projects/reason/conversation/recovery_remote.py"
WATCHDOG_LEAD_SECONDS = 60
MAXIMUM_HOLD_SECONDS = 600 * 60

_START = """
import hashlib, io, json, pathlib, sys, tarfile
directory = pathlib.Path({remote!r}) / {name!r}
if not (directory / 'dispatch.json').is_file():
    raw = b''.join(pathlib.Path({content!r}, part).read_bytes() for part in {parts!r})
    if hashlib.sha256(raw).hexdigest() != {sha256!r}:
        raise RuntimeError('dispatch bytes differ')
    directory.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(raw)) as payload:
        payload.extractall(directory, filter='data')
# The kernel outlives a stage. Its loaded packages still point at the earlier payload.
for loaded in [m for m in sys.modules if m.partition('.')[0] in ('projects', 'dynamislm')]:
    del sys.modules[loaded]
if str(directory) in sys.path:
    sys.path.remove(str(directory))
sys.path.insert(0, str(directory))
from importlib import import_module
worker = import_module({module!r})
print({marker!r} + json.dumps({{'pid': worker.start(directory)}}), flush=True)
"""


def _transport() -> Any:
    from projects.reason.conversation import recovery_colab

    return recovery_colab


class ColabRuntime:
    bills = True

    def __init__(self, directory: Path, *, transport: Any = None, cli: Any = None) -> None:
        self.directory = directory
        self.transport = transport or _transport()
        self.cli, self.watchdog = cli, None
        self.watch = directory
        self.events: Ledger | None = None

    def open(self, session: str, hold_seconds: float) -> Allocation:
        transport = self.transport
        # Nothing from an earlier allocation may decide how this one is released.
        self.watchdog = None
        if self.cli is not None:
            self.cli.target_endpoint = None
        if not WATCHDOG_LEAD_SECONDS < hold_seconds <= MAXIMUM_HOLD_SECONDS:
            raise ValueError("the hold is outside the supported range")
        self.watch = self.directory / f"allocation-{session}"
        self.watch.mkdir(mode=0o700)
        # Provider receipts go to their own chained file, beside the experiment ledger.
        self.events = Ledger(self.watch / "provider.jsonl")
        before = transport._snapshot()
        if (
            before["active_assignment_count"]
            or before["usage_rate_cu_per_hour"]
            or before["provider_assignments"]
        ):
            raise RuntimeError("the account must be idle before an allocation")
        if before["balance"] < hold_seconds / 3600 * transport.MAX_RATE:
            raise RuntimeError("existing units do not cover the hold; purchases are prohibited")
        if self.cli is None:
            self.cli = transport.ColabCLI()
            self.cli._run = transport._colab_read
        self.cli.watchdog_module = __name__
        self.cli.watchdog_seconds = int(hold_seconds - WATCHDOG_LEAD_SECONDS)
        self.watchdog = self.cli.start_watchdog(session, self.watch / "receipt.json")
        transport._verify_allocation(self.cli, session, self.watch, self.events)
        rate = self.events.of("assigned")[-1]["receipt"]["usage_rate_cu_per_hour"]
        return Allocation("T4", rate, before["balance"])

    def run(
        self, session: str, slot: str, module: str, payload: bytes, live: Path, deadline: float
    ) -> Exit:
        if not self.cli.watchdog_alive(self.watchdog):
            return Exit(None, "watchdog ended")
        self._start(session, slot, module, payload)
        result = self.transport._follow(self.cli, session, slot, live, deadline, self.watchdog)
        # "transfer incomplete" can carry exit code 0. The outputs did not all arrive.
        if result["reason"] != "exited":
            return Exit(None, result["reason"])
        return Exit(result["returncode"], "exited")

    def _start(self, session: str, slot: str, module: str, payload: bytes) -> None:
        transport, parts = self.transport, []
        with tempfile.TemporaryDirectory() as temporary:
            for number, begin in enumerate(range(0, len(payload), transport.remote.CHUNK)):
                part = f"{slot}.part{number:03d}"
                local = Path(temporary, part)
                local.write_bytes(payload[begin : begin + transport.remote.CHUNK])
                for _ in range(3):
                    try:
                        if self.cli.upload(session, local, f"{transport.CONTENT}/{part}"):
                            break
                    except transport.ColabCommandError:
                        continue
                else:
                    raise RuntimeError("payload transfer failed")
                parts.append(part)
        code = _START.format(
            content=transport.CONTENT,
            remote=transport.REMOTE,
            name=slot,
            parts=parts,
            sha256=sha256(payload),
            module=module,
            marker=transport._MARKER,
        )
        # The CLI can exit 0 after a remote exception, so ``_call`` needs the printed marker. The
        # remote start is idempotent, so a lost reply cannot launch a second worker.
        if not any(transport._call(self.cli, session, code) for _ in range(3)):
            raise RuntimeError("the remote worker did not start")

    def close(self, session: str) -> bool:
        if self.watchdog is None:
            return True  # Nothing was requested without a watchdog.
        absent = False
        try:
            absent = bool(self.transport._teardown(self.cli, session, self.watch, self.events))
        finally:
            # An unverified release leaves the independent watchdog armed.
            self.cli.finish_watchdog(self.watchdog, absent)
        return absent

    def settled(self) -> float | None:
        after = self.transport._settled_snapshot()
        return None if after is None else float(after["balance"])


if __name__ == "__main__":  # pragma: no cover - the independent watchdog process
    os.umask(0o077)
    if len(sys.argv) != 5 or sys.argv[1] != "watchdog":
        raise SystemExit("this module runs only as a watchdog; use python -m projects.harness")
    _module = _transport()
    _module.TOTAL_SECONDS = MAXIMUM_HOLD_SECONDS
    _module._watchdog(sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]))
