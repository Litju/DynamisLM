"""Run the stages of one charter, account for them, and replay the result.

A stage counts as done only when its worker exited with code 0, every registered output exists,
and the worker's receipt names the payload it ran and the digest of each output. A transport that
reports success without that proof is recorded as INVALID.
"""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from projects.harness import decision
from projects.harness.charter import (
    RELEASE_SECONDS,
    ROOT,
    Charter,
    changed_files,
    load,
    preflight,
    reserve,
)
from projects.harness.ledger import (
    Ledger,
    LedgerError,
    canonical,
    exclusive,
    publish,
    safe_name,
    sha256,
)
from projects.harness.payload import members
from projects.harness.runtime import Exit, Runtime

RECEIPT = "finished.json"
# Between two paid stages: checking the outputs, the gate and sending the next payload.
HANDOVER_SECONDS = 60.0

Validator = Callable[[Mapping[str, bytes]], None]
Payload = Callable[["Run", str], bytes]
# A gate returns True or False, or ``Verdict`` when the reason must be on the record.
Gate = Callable[["Run", str], "bool | Verdict"]
Analysis = Callable[["Run"], Mapping[str, Any]]


class RunError(RuntimeError):
    """The run stopped. The ledger holds the reason."""


@dataclass(frozen=True, slots=True)
class Verdict:
    """Why a gate opened or closed.

    ``ENGINEERING_FAILURE`` means that the evidence cannot be interpreted. ``OUTCOME`` means that
    the evidence is sound and met a registered rule. A study must never report one as the other.

    ``skip`` names later stages that the charter marks optional and that are no longer due. The
    study continues without them, so a rule can end training and still evaluate the checkpoint.
    """

    open: bool
    kind: str
    reason: str
    skip: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in ("OUTCOME", "ENGINEERING_FAILURE") or not self.reason.strip():
            raise ValueError("a verdict needs a known kind and a reason")
        if self.open and self.kind == "ENGINEERING_FAILURE":
            raise ValueError("an engineering failure cannot open a gate")
        if self.skip and not self.open:
            raise ValueError("a closed gate already ends the study")


def outside_repositories(path: Path, root: Path = ROOT) -> None:
    listed = subprocess.run(
        ["git", "worktree", "list", "--porcelain"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    trees = [Path(line[9:]).resolve() for line in listed if line.startswith("worktree ")]
    if any(path.resolve().is_relative_to(tree) for tree in trees):
        raise RunError("keep experiment evidence outside every repository worktree")


def write_receipt(directory: Path, outputs: list[str]) -> None:
    """Called last by a worker. Payload identity comes from the dispatch it actually received."""
    dispatch = (directory / "dispatch.json").read_bytes()
    receipt = {
        "dispatch_sha256": sha256(dispatch),
        "outputs": {name: sha256((directory / "output" / name).read_bytes()) for name in outputs},
    }
    pending = directory / "output" / f".{RECEIPT}"
    pending.write_bytes(canonical(receipt))
    pending.replace(directory / "output" / RECEIPT)


class Run:
    """One charter in one private directory."""

    def __init__(self, directory: Path, charter: Charter, *, root: Path = ROOT) -> None:
        self.directory, self.charter, self.root = directory, charter, root
        self.ledger = Ledger(directory / "ledger.jsonl")
        opened = self.ledger.of("charter")
        if [r["sha256"] for r in opened] != [charter.digest]:
            raise RunError("this directory belongs to another charter")

    @classmethod
    def create(cls, directory: Path, raw: bytes, expected: str, *, root: Path = ROOT) -> Run:
        """Freeze the reviewed charter bytes in a new private directory."""
        outside_repositories(directory, root)
        charter = load(raw, expected)
        directory.mkdir(mode=0o700, parents=True)
        publish(directory / "charter.json", raw)
        Ledger(directory / "ledger.jsonl").append(
            "charter", sha256=charter.digest, id=charter["id"], purpose=charter["purpose"]
        )
        return cls(directory, charter, root=root)

    @classmethod
    def open(cls, directory: Path, expected: str, *, root: Path = ROOT) -> Run:
        return cls(directory, load((directory / "charter.json").read_bytes(), expected), root=root)

    def artifact(self, slot: str, name: str) -> bytes:
        return self.ledger.artifact(self.directory, slot, name)

    def attach(self, name: str, raw: bytes) -> None:
        """Retain a review or human record made outside the stages, so replay can use it."""
        folder = self.directory / "reviews"
        folder.mkdir(mode=0o700, exist_ok=True)
        publish(folder / safe_name(name), raw)
        if not self.ledger.of("review", name=name):
            self.ledger.append("review", name=name, sha256=sha256(raw))

    def attached(self, name: str) -> bytes:
        records = self.ledger.of("review", name=name)
        raw = (self.directory / "reviews" / safe_name(name)).read_bytes() if records else b""
        if [r["sha256"] for r in records] != [sha256(raw)]:
            raise RunError(f"review {name} is missing or differs from the ledger")
        return raw

    def completed(self, slot: str) -> bool:
        return self.ledger.outcome(slot) == "COMPLETED"

    def skipped(self) -> set[str]:
        """Optional stages that a recorded gate or a failure in their group released."""
        lapsed = {name for r in self.ledger.of("lapsed") for name in r["slots"]}
        return lapsed | {name for r in self.ledger.of("gate") for name in r.get("skip", ())}

    def _lapse(self, stage: Mapping[str, Any], reason: str) -> bool:
        """Release a failed optional stage and the untried rest of its group."""
        group = stage.get("optional")
        if group is None:
            return False
        stages = self.charter["stages"]
        at = [s["name"] for s in stages].index(stage["name"])
        slots = [s["name"] for s in stages[at:] if s.get("optional") == group]
        self.ledger.append("lapsed", after=stage["name"], slots=slots, reason=reason)
        return True

    def _dead_end(self) -> str | None:
        """A required stage that failed and can never run again."""
        if self.ledger.unreleased():
            return None
        spent = self.ledger.spent()["allocations"] >= self.charter["budget"]["allocations"]
        closed = any(not r["open"] for r in self.ledger.of("gate"))
        for stage in self.charter["stages"]:
            name, state = stage["name"], self.ledger.outcome(stage["name"])
            if state == "COMPLETED" or name in self.skipped() or "optional" in stage:
                continue
            tried = len(self.ledger.of("attempt", slot=name))
            if closed or not (spent or tried >= stage["attempts"]):
                return None
            return f"required stage {name} ended {state or 'without starting'}"
        return None

    def status(self) -> dict[str, Any]:
        skipped = self.skipped()
        return {
            "charter": self.charter.digest,
            "stages": {
                s["name"]: self.ledger.outcome(s["name"])
                or ("SKIPPED" if s["name"] in skipped else "PENDING")
                for s in self.charter["stages"]
            },
            "spent": self.ledger.spent(),
            "possibly_running": self.ledger.unreleased(),
            "gates": {
                r["after"]: {k: r[k] for k in ("open", "basis", "reason", "skip") if k in r}
                for r in self.ledger.of("gate")
            },
            "decision": (self.ledger.of("decision") or [{}])[-1].get("decision"),
        }

    # ------------------------------------------------------------ execution

    def _check(self, stage: Mapping[str, Any], files: Mapping[str, bytes], payload: bytes) -> None:
        """Raise unless the outputs prove that this payload ran to the end."""
        missing = [n for n in (*stage["outputs"], RECEIPT) if not files.get(n)]
        if missing:
            raise RunError(f"missing or empty outputs: {', '.join(missing)}")
        try:
            receipt = json.loads(files[RECEIPT])
            named = dict(receipt["outputs"])
            ran = receipt["dispatch_sha256"]
        except (ValueError, KeyError, TypeError):
            raise RunError("the worker receipt is unreadable") from None
        if ran != sha256(members(payload)["dispatch.json"]):
            raise RunError("the worker ran another dispatch")
        if not set(stage["outputs"]) <= set(named) or any(
            name not in files or sha256(files[name]) != digest for name, digest in named.items()
        ):
            raise RunError("outputs differ from the worker receipt")

    def _attempt(
        self,
        runtime: Runtime,
        session: str,
        stage: Mapping[str, Any],
        payload: bytes,
        validate: Validator | None,
        deadline: float,
    ) -> bool:
        name = stage["name"]
        number = self.ledger.begin(name, sha256(payload), session, stage["attempts"])
        live = self.directory / f"{name}.{number}"
        live.mkdir(mode=0o700)
        result = Exit(None, "controller lost")
        try:
            result = runtime.run(
                session, f"{name}.{number}", stage["module"], payload, live, deadline
            )
        finally:
            # Partial output is evidence too, so it is registered whatever happened.
            files = self._collect(live, name, number)
            if result.returncode is None:
                self.ledger.end(name, number, "INTERRUPTED", reason=result.reason)
        if result.returncode is None:
            return False
        if result.returncode != 0:
            self.ledger.end(name, number, "FAILED", reason=f"exit code {result.returncode}")
            return False
        try:
            self._check(stage, files, payload)
            if validate is not None:
                validate(files)
        except Exception as error:  # Whatever a validator raises, the output was not accepted.
            reason = f"{type(error).__name__}: {error}"[:500]
            self.ledger.end(name, number, "INVALID", reason=reason)
            return False
        self.ledger.end(name, number, "COMPLETED", reason=result.reason)
        return True

    def _collect(self, live: Path, name: str, number: int) -> dict[str, bytes]:
        files = {}
        for path in sorted(live.iterdir()) if live.is_dir() else []:
            if path.is_file() and not path.is_symlink() and not path.name.startswith("."):
                files[path.name] = path.read_bytes()
                self.ledger.register(live, name, number, path.name)
        return files

    def reconcile(self) -> None:
        """Close attempts that a dead controller left open. Their partial output is kept."""
        for item in self.ledger.open_attempts():
            self._collect(
                self.directory / f"{item['slot']}.{item['attempt']}", item["slot"], item["attempt"]
            )
            self.ledger.end(item["slot"], item["attempt"], "INTERRUPTED", reason="controller lost")

    def execute(
        self,
        runtime: Runtime,
        payload: Payload,
        *,
        validators: Mapping[str, Validator] | None = None,
        gate: Gate | None = None,
    ) -> dict[str, Any]:
        """Spend at most one allocation on the pending stages, in order."""
        validators = validators or {}
        with exclusive(self.directory):
            self.ledger = Ledger(self.directory / "ledger.jsonl")
            self.reconcile()
            if running := self.ledger.unreleased():
                raise RunError(f"verify that {running} is released before a new allocation")
            # A gate that was due and never recorded runs before anything else does.
            for stage in self.charter["stages"]:
                if self.completed(stage["name"]) and not self._gate(stage, gate):
                    raise RunError(f"the gate after {stage['name']} closed this charter")
            if self.ledger.of("decision"):
                raise RunError("this charter is decided; further work needs a new charter")
            skipped = self.skipped()
            pending = [
                s
                for s in self.charter["stages"]
                if self.ledger.outcome(s["name"]) != "COMPLETED" and s["name"] not in skipped
            ]
            if not pending:
                return self.status()
            budget, spent = self.charter["budget"], self.ledger.spent()
            blockers = [
                b
                for b in preflight(self.charter, self.root, spent)
                if not b.code.endswith("BUDGET")
            ]
            if blockers:
                raise RunError(
                    "; ".join(f"{b.code}: {b.problem} -> {b.action}" for b in blockers[:5])
                )
            if getattr(runtime, "bills", True) and not (
                budget["max_rate"] and any("gpu" in s["uses"] for s in pending)
            ):
                raise RunError("this charter does not provide for a billed runtime")
            margin = reserve(self.charter)
            needed, left = pending[0]["seconds"] + margin, budget["seconds"] - spent["seconds"]
            if spent["allocations"] >= budget["allocations"]:
                raise RunError("every authorized allocation is used")
            if budget["max_rate"]:
                left = min(left, (budget["units"] - spent["units"]) * 3600 / budget["max_rate"])
            # The same tolerance as ``preflight``: an exactly sufficient budget is sufficient.
            if left < needed - 1e-6:
                raise RunError("the remaining budget is too small for the next stage")
            # A free runtime gets slack for scheduling. It has no teardown to protect.
            hold = min(sum(s["seconds"] for s in pending) + margin, max(left, needed))
            hold += 0.0 if margin else RELEASE_SECONDS
            self._allocate(runtime, pending, payload, validators, gate, hold)
            return self.status()

    def _gate(self, stage: Mapping[str, Any], gate: Gate | None) -> bool:
        """The recorded verdict of a gated stage. It is computed once and then stands."""
        if not stage["gated"] or stage["name"] in self.skipped():
            return True
        recorded = self.ledger.of("gate", after=stage["name"])
        if not recorded:
            if gate is None:
                raise RunError(f"{stage['name']} needs its gate before the study continues")
            verdict = gate(self, stage["name"])
            facts: dict[str, Any] = {"open": bool(verdict)}
            if isinstance(verdict, Verdict):
                facts = {"open": verdict.open, "basis": verdict.kind, "reason": verdict.reason}
                if verdict.skip:
                    self._skippable(stage, verdict.skip)
                    facts["skip"] = list(verdict.skip)
                if not verdict.open and verdict.kind == "ENGINEERING_FAILURE":
                    # Unusable optional evidence is set aside like a failed optional stage.
                    if self._lapse(stage, f"unusable evidence: {verdict.reason}"):
                        return True
            recorded = [self.ledger.append("gate", after=stage["name"], **facts)]
        return bool(recorded[0]["open"])

    def _skippable(self, stage: Mapping[str, Any], names: tuple[str, ...]) -> None:
        """Only later, untried stages that the charter calls optional may be released."""
        stages = self.charter["stages"]
        at = [s["name"] for s in stages].index(stage["name"])
        optional = {s["name"] for s in stages[at + 1 :] if "optional" in s}
        if not set(names) <= optional or any(self.ledger.outcome(n) for n in names):
            raise RunError(f"{stage['name']} cannot skip {sorted(names)}")

    def _allocate(
        self,
        runtime: Runtime,
        pending: list[Mapping[str, Any]],
        payload: Payload,
        validators: Mapping[str, Validator],
        gate: Gate | None,
        hold: float,
    ) -> None:
        budget = self.charter["budget"]
        session = f"{self.charter.digest[:8]}-{len(self.ledger.of('allocation')) + 1}"
        self.ledger.append(
            "allocation", session=session, hold_seconds=hold, max_rate=budget["max_rate"]
        )
        start, wall = time.monotonic(), time.time()
        rate, before, absent = budget["max_rate"], None, False
        try:
            allocation = runtime.open(session, hold)
            rate, before = allocation.rate, allocation.balance
            self.ledger.append(
                "assigned", session=session, hardware=allocation.hardware, rate=rate, balance=before
            )
            if rate > budget["max_rate"]:
                raise RunError(f"the provider charges {rate}, above {budget['max_rate']}")
            deadline = start + hold - (RELEASE_SECONDS if rate else 0.0)
            for number, stage in enumerate(pending):
                skipped = self.skipped()
                if stage["name"] in skipped:
                    continue
                if deadline - time.monotonic() < stage["seconds"]:
                    self.ledger.append("not_started", slot=stage["name"], reason="too little time")
                    if self._lapse(stage, "too little time"):
                        continue
                    break
                stage_end = time.monotonic() + stage["seconds"]
                if rate:
                    # Paid time that an earlier stage did not use goes to this one. What the later
                    # stages were promised stays reserved for them.
                    later = sum(
                        s["seconds"] + HANDOVER_SECONDS
                        for s in pending[number + 1 :]
                        if s["name"] not in skipped
                    )
                    stage_end = max(stage_end, deadline - later)
                stage_end = min(deadline, stage_end)
                self.ledger.append(
                    "window",
                    slot=stage["name"],
                    seconds=round(stage_end - time.monotonic(), 1),
                )
                done = self._attempt(
                    runtime,
                    session,
                    stage,
                    payload(self, stage["name"]),
                    validators.get(stage["name"]),
                    stage_end,
                )
                if not done:
                    state = str(self.ledger.outcome(stage["name"]))
                    required = any("optional" not in s for s in pending[number + 1 :])
                    ended = self.ledger.of("attempt_ended", slot=stage["name"])[-1]
                    # A transfer fails only after the worker was seen to stop.
                    stopped = ended["reason"] == "transfer incomplete"
                    if state == "INTERRUPTED" and required and not stopped:
                        break  # Its worker may still hold the hardware that the next one needs.
                    if self._lapse(stage, state):
                        continue
                    break
                if not self._gate(stage, gate):
                    break
        finally:
            try:
                absent = runtime.close(session)
            finally:
                after = runtime.settled() if absent else None
                used = None if before is None or after is None else max(0.0, before - after)
                self.ledger.append(
                    "released",
                    session=session,
                    verified=absent,
                    # Host sleep stops the monotonic clock but not the billing.
                    elapsed_seconds=round(max(time.monotonic() - start, time.time() - wall), 3),
                    rate=rate,
                    settled_units=used,
                )
        if not absent:
            raise RunError(f"teardown of {session} is unverified; check the provider now")
        spent = self.ledger.spent()
        if spent["units"] > budget["units"] or spent["seconds"] > budget["seconds"]:
            raise RunError(f"the allocation exceeded its envelope: {spent}")

    def confirm_released(self, session: str, evidence: str) -> None:
        """Record outside proof that a session is gone. It stays charged for its whole hold."""
        if session not in self.ledger.unreleased() or not evidence.strip():
            raise RunError("name an unreleased session and the evidence of its release")
        (allocation,) = self.ledger.of("allocation", session=session)
        self.ledger.append(
            "released",
            session=session,
            verified=True,
            elapsed_seconds=allocation["hold_seconds"],
            rate=allocation["max_rate"],
            settled_units=None,
            evidence=evidence,
        )

    # ------------------------------------------------------------ decision

    def _measure(self, analyse: Analysis) -> tuple[bytes, dict[str, Any]]:
        if changed := changed_files(self.charter, self.root):
            raise RunError(
                f"{changed[0].problem} is not the reviewed version; compute results from the "
                "commit that the charter binds"
            )
        if ended := self._dead_end():
            # The evidence stays in the ledger. No comparison exists, so none is computed.
            return canonical({}), {"decision": "INCONCLUSIVE", "rule": None, "reason": ended}
        # A closed gate ends the study early. Its remaining stages were never due.
        closed = {r["after"] for r in self.ledger.of("gate") if not r["open"]}
        skipped = self.skipped()
        spent = self.ledger.spent()["allocations"] >= self.charter["budget"]["allocations"]
        for stage in self.charter["stages"]:
            if stage["name"] in skipped or (
                "optional" in stage and self.ledger.outcome(stage["name"]) != "COMPLETED" and spent
            ):
                continue
            for name in (*stage["outputs"], RECEIPT):
                self.artifact(stage["name"], name)
            if stage["gated"] and not self.ledger.of("gate", after=stage["name"]):
                raise RunError(f"the gate after {stage['name']} was never recorded")
            if stage["name"] in closed:
                break
        metrics = json.loads(canonical(dict(analyse(self))))
        unregistered = set(metrics) - set(self.charter["analysis"]["metrics"])
        if unregistered:
            raise RunError(f"unregistered metrics: {sorted(unregistered)}")
        return canonical(metrics), decision.decide(self.charter["decisions"], metrics)

    def conclude(self, analyse: Analysis) -> dict[str, Any]:
        """Compute the registered metrics once and record the decision they imply."""
        with exclusive(self.directory):
            self.ledger = Ledger(self.directory / "ledger.jsonl")
            if self.ledger.of("decision"):
                raise RunError("this charter already has its decision; use replay")
            metrics, outcome = self._measure(analyse)
            publish(self.directory / "metrics.json", metrics)
            self.ledger.append("decision", metrics_sha256=sha256(metrics), **outcome)
            publish(self.directory / "DECISION.md", self.record().encode())
            return outcome

    def replay(self, analyse: Analysis) -> dict[str, Any]:
        """Recompute everything from retained bytes and require the recorded result."""
        self.ledger = Ledger(self.directory / "ledger.jsonl")
        recorded = self.ledger.of("decision")
        if len(recorded) != 1:
            raise RunError("there is no recorded decision to replay")
        metrics, outcome = self._measure(analyse)
        if sha256(metrics) != recorded[0]["metrics_sha256"] or any(
            recorded[0][k] != v for k, v in outcome.items()
        ):
            raise RunError("replay does not reproduce the recorded decision")
        return outcome

    def record(self) -> str:
        """The scientific decision record, written from the charter and the ledger."""
        final, spent = self.ledger.of("decision")[-1], self.ledger.spent()
        attempts = [
            f"| {a['slot']} | {a['attempt']} | {a['outcome']} | {a.get('reason', '')} |"
            for a in self.ledger.of("attempt_ended")
        ]
        attempts += [
            f"| {name} |  | SKIPPED | gate after {r['after']}: {r['reason']} |"
            for r in self.ledger.of("gate")
            for name in r.get("skip", ())
        ]
        attempts += [
            f"| {name} |  | RELEASED | {r['after']}: {r['reason']} |"
            for r in self.ledger.of("lapsed")
            for name in r["slots"]
        ]
        qualification = {
            "ENGINEERING_QUALIFICATION": "Software mechanics only. No model learned anything here.",
            "DEVELOPMENT": "A development result. It does not qualify a model.",
            "CONFIRMATORY": "Release still needs its own reviewed decision.",
        }[self.charter["purpose"]]
        return "\n".join(
            [
                f"# {self.charter['id']}: {final['decision']}",
                "",
                f"**Hypothesis.** {self.charter['hypothesis']}",
                "",
                f"**Rule applied.** {final['reason']}",
                "",
                f"**Scope.** {qualification}",
                "",
                f"**If unfavourable.** {self.charter['if_unfavourable']}",
                "",
                "| Stage | Attempt | Outcome | Reason |",
                "| --- | ---: | --- | --- |",
                *attempts,
                "",
                f"Compute charged: {spent['units']:.3f} units, {spent['seconds']:.0f} s, "
                f"{spent['allocations']} allocation(s).",
                "",
                f"Charter SHA-256 `{self.charter.digest}`; metrics SHA-256 "
                f"`{final['metrics_sha256']}`.",
                "",
            ]
        )


__all__ = ["RECEIPT", "LedgerError", "Run", "RunError", "Verdict", "write_receipt"]
