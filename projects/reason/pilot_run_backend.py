"""Real-weight backend for the RES-947 pilot driver (owner-authorized execution only).

Every method mirrors an already reviewed path: ``sft.train_pilot`` (singleton schedule,
grantless internal pilot admission), ``adapter_serving.convert_adapter``, the Phase 5
qualification flow (``adapter_qualification.qualify``) with the frozen Q8_0 thresholds and
``REASON_DEADLINE_GATE``, and ``open_adapter_gguf`` for free generation. Nothing here
loosens a threshold or substitutes a runtime: a failing gate is reported, never retried
elsewhere. Unit tests replace this backend with a fake; it is exercised for real only by
the owner-authorized run.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import re
import stat
import subprocess
import tarfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path
from typing import Any, cast

from dynamislm.serialization import canonical_data, canonical_hash
from projects.action.inference.a03_model_core import digest
from projects.reason.adapter_serving import (
    Q8_0_SERVING_THRESHOLDS,
    REASON_DEADLINE_GATE,
    AdapterGguf,
    ConvertedAdapter,
    TokenScores,
    adapter_is_discriminating,
    compare_scores,
    convert_adapter,
    greedy_agreement,
    max_abs_difference,
    native_teacher_forced,
    open_adapter_gguf,
    primary_adapter_profile,
    scores_identical,
    screen_fixed_sequences,
    verify_llama_source,
)
from projects.reason.environments import Environment
from projects.reason.gguf_profile import (
    GGUF_SHA256,
    LLAMA_BINARY_SHA256,
    LLAMA_REVISION,
    PRIMARY_PROFILE,
    _verify_file,
)
from projects.reason.inference_protocol import InferenceArm, build_prompt
from projects.reason.local_profile import (
    QWEN17,
    _generate,
    aligned_target,
    cuda_runtime_identity,
    encode_prompt,
    load_local,
    load_tokenizer,
    runtime_identity,
    verify_artifacts,
)
from projects.reason.pilot_curriculum import PILOT_VERSION, pilot_registry
from projects.reason.pilot_experiment import ARMS, PilotArm, _c04_worked, development_cases
from projects.reason.pilot_experiment import frozen_plan as _frozen_plan
from projects.reason.pilot_run import (
    PLAN_SHA256,
    TRAINED_ARMS,
    Limits,
    RunRefusedError,
    Server,
    arm_slug,
)
from projects.reason.supervision_structures import development_cases as c04_development
from projects.reason.supervision_structures import training_cases as c04_training

REPOSITORY = Path(__file__).resolve().parents[2]
TOKENIZER_IDENTITY = f"{QWEN17.model}@{QWEN17.revision}"
GREEDY_TOKENS = 32
ISOLATION_SCHEMA = "reason-c12-reserve-isolation/1.0.0"
# The custodian tool's fixed check list (work/res-947-custodian-reserve-isolation).
ISOLATION_CHECKS = frozenset(
    {
        "custody_valid",
        "clean_checkout",
        "pilot_verified",
        "reserve_verified",
        "joint_isolation",
        "shape_c04_disjoint",
        "shape_canonical_disjoint",
        "subtree_disjoint",
        "canonical_step_disjoint",
        "reserved_names_disjoint",
        "numerical_givens_disjoint",
        "numerical_answers_disjoint",
        "nn1_three_phase_full_shape_disjoint",
        "nn1_three_phase_subtree_disjoint",
        "nn1_three_phase_from_rest_without_intermediate_velocity",
        "nn2_apex_full_shape_disjoint",
        "nn2_apex_subtree_disjoint",
        "nn2_apex_without_momentum_or_velocity_update",
        "nn3_threshold_full_shape_disjoint",
        "nn3_threshold_subtree_disjoint",
        "nn3_least_impulse_unexposed",
    }
)
_ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "metadata.json")
Sequences = tuple[tuple[list[int], list[int]], ...]


@dataclass(frozen=True)
class RunConfig:
    snapshot: Path
    gguf: Path
    llama_source: Path
    llama_binary: Path
    isolation_evidence: Path | None
    interpreter: Path
    grants: Path | None = None
    device: str = "cpu"
    quantized: bool = True
    rehearsal: Path | None = None

    def as_json(self) -> dict[str, Any]:
        return {
            key: str(value) if isinstance(value, Path) else value
            for key, value in self.__dict__.items()
        }


def _sha(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def check_isolation_evidence(raw: bytes) -> dict[str, Any]:
    """Accept only the custodian's complete PASS; never infer independent custody."""
    try:
        evidence = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RunRefusedError("reserve-isolation evidence is not JSON") from exc
    identifiers = evidence.get("identifiers") if isinstance(evidence, dict) else None
    checks = evidence.get("checks") if isinstance(evidence, dict) else None
    if (
        not isinstance(evidence, dict)
        or evidence.get("schema") != ISOLATION_SCHEMA
        or evidence.get("result") != "PASS"
        or evidence.get("failure_code") is not None
        or evidence.get("independent_custody") is not False
        or not isinstance(checks, dict)
        or set(checks) != ISOLATION_CHECKS
        or any(value is not True for value in checks.values())
        or not isinstance(identifiers, dict)
        or identifiers.get("pilot_curriculum_version") != PILOT_VERSION
        or identifiers.get("pilot_registry_digest") != pilot_registry().digest
        or identifiers.get("pilot_development_registry_digest")
        != pilot_registry("development").digest
        or re.fullmatch(r"hmac-sha256:[0-9a-f]{64}", str(evidence.get("reserve_commitment")))
        is None
    ):
        raise RunRefusedError("reserve isolation has no complete custodian PASS for this pilot")
    return {
        "evidence_sha256": _sha(raw),
        "repository_commit": identifiers.get("repository_commit"),
        "tool_source_sha256": identifiers.get("tool_source_sha256"),
        "reserve_commitment": evidence["reserve_commitment"],
        "independent_custody": False,
    }


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPOSITORY, check=True, capture_output=True, text=True
    ).stdout


def gate_sequence_text() -> dict[PilotArm, tuple[tuple[str, str], ...]]:
    """Registered gate sequences: public C04 derivations with each arm's own target.

    The order is fixed (case identity, then authored derivation order). Arm A is scored
    on the C04 worked targets it is decoded by. Identical texts are kept once.
    """
    cases = sorted((*c04_training(), *c04_development()), key=lambda case: case.task.id)
    out: dict[PilotArm, tuple[tuple[str, str], ...]] = {}
    for arm, spec in ARMS.items():
        encode = spec.encode or _c04_worked
        seen: list[tuple[str, str]] = []
        for case in cases:
            prompt = build_prompt(case.task, InferenceArm.DIRECT)
            for solution in case.worked_solutions:
                item = (prompt, encode(solution))
                if item not in seen:
                    seen.append(item)
        out[arm] = tuple(seen)
    return out


def gate_sequences(tokenizer: Any) -> dict[PilotArm, Sequences]:
    native = PRIMARY_PROFILE.native
    return {
        arm: tuple(
            (list(prefix), list(target))
            for prefix, target in (
                aligned_target(tokenizer, native, prompt, text) for prompt, text in items
            )
        )
        for arm, items in gate_sequence_text().items()
    }


class _Server:
    def __init__(self, engine: AdapterGguf, names: Mapping[PilotArm, str | None]) -> None:
        self.engine = engine
        self.names = names

    def generate(
        self, arm: PilotArm, case: Environment, *, cap: int, deadline_seconds: float
    ) -> dict[str, Any]:
        native = PRIMARY_PROFILE.native
        ids = encode_prompt(
            self.engine.tokenizer, native, build_prompt(case.task, InferenceArm.DIRECT)
        )
        started = time.monotonic()
        try:
            out = self.engine.complete(ids, cap, self.names[arm], timeout_seconds=deadline_seconds)
        except TimeoutError:
            return {
                "finish_reason": "deadline",
                "new_tokens": 0,
                "prompt_tokens": len(ids),
                "text": "",
                "token_ids": [],
                "wall_seconds": time.monotonic() - started,
            }
        return {
            "finish_reason": out["finish_reason"],
            "new_tokens": out["new_tokens"],
            "prompt_tokens": len(ids),
            "text": self.engine.tokenizer.decode(
                out["token_ids"], skip_special_tokens=True, clean_up_tokenization_spaces=False
            ),
            "token_ids": out["token_ids"],
            "wall_seconds": out["wall_seconds"],
        }


class _NativeServer:
    def __init__(self, tokenizer: Any, model: Any, adapters: bool) -> None:
        self.tokenizer = tokenizer
        self.model = model
        self.adapters = adapters

    @contextmanager
    def _activate(self, arm: PilotArm) -> Iterator[None]:
        if self.adapters and arm is PilotArm.A:
            with self.model.disable_adapter():
                yield
            return
        if self.adapters:
            self.model.set_adapter(arm.value)
        self.model.eval()
        yield

    def signature(self, arm: PilotArm, items: Sequences) -> tuple[list[TokenScores], list[int]]:
        with self._activate(arm):
            scores = [native_teacher_forced(self.model, prefix, target) for prefix, target in items]
            out = _generate(
                self.model,
                self.tokenizer,
                PRIMARY_PROFILE.native,
                items[0][0],
                max_new_tokens=GREEDY_TOKENS,
            )
        return scores, out["token_ids"]

    def generate(
        self, arm: PilotArm, case: Environment, *, cap: int, deadline_seconds: float
    ) -> dict[str, Any]:
        profile = replace(PRIMARY_PROFILE.native, timeout_seconds=int(deadline_seconds))
        prompt = encode_prompt(
            self.tokenizer, profile, build_prompt(case.task, InferenceArm.DIRECT)
        )
        with self._activate(arm):
            out = _generate(self.model, self.tokenizer, profile, prompt, max_new_tokens=cap)
        return {
            "finish_reason": out["finish_reason"],
            "wall_seconds": out["seconds"],
            "token_ids": out["token_ids"],
            "text": out["text"],
            "prompt_tokens": len(prompt),
            "new_tokens": len(out["token_ids"]),
        }


class RealBackend:
    def __init__(self, config: RunConfig) -> None:
        self.config = config

    @classmethod
    def from_config(cls, raw: Mapping[str, Any]) -> RealBackend:
        return cls(
            RunConfig(
                **{
                    key: Path(raw[key])
                    for key in (
                        "snapshot",
                        "gguf",
                        "llama_source",
                        "llama_binary",
                        "interpreter",
                    )
                },
                isolation_evidence=Path(raw["isolation_evidence"])
                if raw.get("isolation_evidence")
                else None,
                grants=Path(raw["grants"]) if raw.get("grants") else None,
                device=raw.get("device", "cpu"),
                quantized=raw.get("quantized", True),
                rehearsal=Path(raw["rehearsal"]) if raw.get("rehearsal") else None,
            )
        )

    def isolation(self, commit: str) -> dict[str, Any]:
        path = self.config.isolation_evidence
        if path is None:
            if self.config.device != "cuda":
                raise RunRefusedError("CPU requires reserve-isolation evidence")
            return {"result": "UNVERIFIED", "independent_custody": False}
        evidence = check_isolation_evidence(path.read_bytes())
        if self.config.device == "cuda":
            source = (REPOSITORY / "projects/reason/reserve_isolation.py").read_bytes()
            if (
                evidence["tool_source_sha256"] != _sha(source)
                or evidence["repository_commit"] != commit
            ):
                raise RunRefusedError(
                    "reserve-isolation evidence differs from the reviewed checkout"
                )
        return {**evidence, "result": "PASS"} if self.config.device == "cuda" else evidence

    def development_cases(self) -> tuple[Environment, ...]:
        return development_cases()

    # -- preflight ----------------------------------------------------------------------

    def preflight(self, run_dir: Path, limits: Limits) -> dict[str, Any]:
        config = self.config
        native = PRIMARY_PROFILE.native
        cuda = config.device == "cuda"
        runtime = cuda_runtime_identity() if cuda else runtime_identity()
        verify_artifacts(config.snapshot, native.candidate)
        if config.quantized:
            _verify_file(config.gguf, GGUF_SHA256)
            _verify_file(config.llama_binary, LLAMA_BINARY_SHA256)
            verify_llama_source(config.llama_source)
        if native.threads != limits.cpu_threads:
            raise RunRefusedError("the pinned profile does not use the authorized thread count")
        sft = import_module("projects.reason.sft")
        if not callable(getattr(sft, "train_pilot", None)) or not callable(
            getattr(sft, "write_pilot_shards", None)
        ):
            raise RunRefusedError("the singleton pilot trainer and admission are not merged")
        tokenizer = load_tokenizer(config.snapshot, native, **({"device": "cuda"} if cuda else {}))

        def count(prompt: str, target: str) -> tuple[int, int]:
            prefix, tail = aligned_target(tokenizer, native, prompt, target)
            return len(prefix), len(tail)

        plan = _frozen_plan(count, tokenizer_identity=TOKENIZER_IDENTITY)
        if plan["plan_sha256"] != PLAN_SHA256:
            raise RunRefusedError("the frozen plan does not recompute under the pinned tokenizer")
        shards = run_dir / "shards"
        if not shards.exists():
            sft.write_pilot_shards(shards)
        manifest = json.loads((shards / "pilot-train" / "manifest.json").read_bytes())
        shard_digests: dict[str, str] = {}
        grant_digests: dict[str, str] = {}
        for arm in TRAINED_ARMS:
            path = shards / "pilot-train" / f"{arm.value}.jsonl"
            expected = plan["arms"][arm.value]["corpus_sha256"]
            if cuda:
                _, observed = sft._admit_pilot_rows(shards, arm, cuda=True)
            else:
                observed = _sha(path.read_bytes())
            if (
                path.is_symlink()
                or observed != expected
                or manifest["shards"][arm.value]["sha256"] != expected
            ):
                raise RunRefusedError(f"pilot shard for {arm.name} differs from the frozen plan")
            shard_digests[arm.value] = observed
            if cuda and config.grants is not None:
                from projects.reason.pilot_admission import authorize_pilot_shard

                grant = self._grant(arm)
                authorize_pilot_shard(arm, path.read_bytes(), grant)
                grant_digests[arm.value] = _sha(grant)
        if manifest.get("frozen_plan_sha256") != PLAN_SHA256:
            raise RunRefusedError("shard manifest does not name the frozen plan")
        commit = _git("rev-parse", "HEAD").strip()
        isolation = self.isolation(commit)
        if cuda:
            from projects.reason.colab_pilot import verify_rehearsal

            if config.rehearsal is None:
                raise RunRefusedError("a verified CUDA rehearsal is required")
            rehearsal_sha256 = verify_rehearsal(config.rehearsal, runtime)
        sequences = gate_sequences(tokenizer)
        registered: dict[str, Any] = {}
        for arm, items in sequences.items():
            screen_fixed_sequences(tokenizer, items, native.candidate.eos)
            tokens = sum(len(target) for _, target in items)
            if ARMS[arm].trained and tokens < limits.gate_min_target_tokens:
                raise RunRefusedError(
                    f"{arm.name} has {tokens} public gate target tokens; at least "
                    f"{limits.gate_min_target_tokens} are required and no further public "
                    "derivations exist"
                )
            registered[arm.value] = {
                "sequences": len(items),
                "target_tokens": tokens,
                "token_ids_sha256": canonical_hash([[p, t] for p, t in items]),
            }
        if _git("status", "--porcelain", "--untracked-files=no"):
            raise RunRefusedError("the code checkout has uncommitted tracked changes")
        return {
            "plan_sha256": plan["plan_sha256"],
            "code_commit": commit,
            "runtime": runtime,
            **(
                {
                    "cuda_profile": "reason-c12-colab-cuda/1.0.0",
                    "cuda_profile_identity": canonical_hash(runtime),
                    "rehearsal_sha256": rehearsal_sha256,
                    "training_admission": (
                        "res416-live-exact-bytes"
                        if config.grants is not None
                        else "exact-internal-c12-pilot-train"
                    ),
                    "training_grants": grant_digests,
                }
                if cuda
                else {}
            ),
            "native_initialization": canonical_hash(native.candidate),
            "native_profile": native.identity,
            "base_gguf_sha256": GGUF_SHA256 if config.quantized else None,
            "llama": (
                {"revision": LLAMA_REVISION, "binary_sha256": LLAMA_BINARY_SHA256}
                if config.quantized
                else None
            ),
            "tokenizer": TOKENIZER_IDENTITY,
            "shards": shard_digests,
            "reserve_isolation": isolation,
            "gate_sequences": registered,
            "development_inventory_digest": plan["evaluation"]["inventory_digest"],
            "development_registry_digest": plan["evaluation"]["registry_digest"],
            "thresholds": canonical_data(Q8_0_SERVING_THRESHOLDS),
            "deadline_gate": canonical_data(REASON_DEADLINE_GATE),
        }

    # -- training -----------------------------------------------------------------------

    def _grant(self, arm: PilotArm) -> bytes:
        if self.config.grants is None:
            raise RunRefusedError("a directory of live RES-416 TRAIN grants is required")
        directory = self.config.grants
        if directory.is_symlink() or not directory.is_dir():
            raise RunRefusedError("expected a regular directory of RES-416 grants")
        file = directory / f"{arm.value}.json"
        try:
            fd = os.open(file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError as exc:
            raise RunRefusedError(f"missing live RES-416 TRAIN grant for {arm.value}") from exc
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise RunRefusedError("RES-416 grant must be a regular file")
            return stream.read()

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
    ) -> dict[str, Any]:
        sft = import_module("projects.reason.sft")
        checkpoint = None if resume is None else sft.ResumeCheckpoint(*resume)
        metrics = sft.train_pilot(
            self.config.snapshot,
            bundle,
            output,
            arm=arm,
            stop_at=stop_at,
            **(
                {
                    "config": sft.CudaPilotSftConfig(),
                    "grant": self._grant(arm) if self.config.grants is not None else None,
                }
                if self.config.device == "cuda"
                else {}
            ),
            resume=checkpoint,
            deadline=deadline,
            emit=emit,
        )
        return dict(json.loads(json.dumps(metrics, default=str)))

    # -- conversion ---------------------------------------------------------------------

    def convert(
        self, arm: PilotArm, checkpoint: Path, checkpoint_sha256: str, workdir: Path
    ) -> dict[str, Any]:
        if digest(checkpoint) != checkpoint_sha256:
            raise ValueError("trained checkpoint digest differs from the ledger")
        peft_dir = workdir / "peft"
        peft_dir.mkdir(mode=0o700)
        with tarfile.open(checkpoint, "r:") as handle:
            for name in _ADAPTER_FILES:
                member = handle.getmember(name)
                stream = handle.extractfile(member)
                if not member.isfile() or stream is None:
                    raise ValueError("checkpoint adapter member is not a regular file")
                (peft_dir / name).write_bytes(stream.read())
        run_dir = workdir.parents[2]
        if not self.config.quantized:
            return {
                "arm": arm.value,
                "checkpoint_sha256": checkpoint_sha256,
                "peft": str(peft_dir.relative_to(run_dir)),
                "peft_sha256": {name: digest(peft_dir / name) for name in _ADAPTER_FILES},
            }
        gguf = workdir / f"{arm_slug(arm)}.gguf"
        receipt = convert_adapter(
            peft_dir,
            self.config.snapshot,
            PRIMARY_PROFILE.native,
            self.config.llama_source,
            self.config.interpreter,
            gguf,
            name=arm_slug(arm),
        )
        run_dir = workdir.parents[2]
        return {
            "arm": arm.value,
            "checkpoint_sha256": checkpoint_sha256,
            "peft": str(peft_dir.relative_to(run_dir)),
            "gguf": str(gguf.relative_to(run_dir)),
            "peft_sha256": {name: digest(peft_dir / name) for name in _ADAPTER_FILES},
            "gguf_sha256": receipt.adapter.gguf_sha256,
            "adapter": canonical_data(receipt.adapter),
            "base_config_sha256": receipt.base_config_sha256,
            "native_initialization": receipt.native_initialization,
            "converter": list(receipt.converter),
            "outtype": receipt.outtype,
            "seconds": receipt.seconds,
            "gguf_metadata": canonical_data(receipt.gguf_metadata),
        }

    # -- serving gate -------------------------------------------------------------------

    def _profile(self, adapters: Mapping[PilotArm, Mapping[str, Any]]) -> Any:
        return primary_adapter_profile(
            [ConvertedAdapter(**adapters[arm]["adapter"]) for arm in sorted(adapters)]
        )

    def _files(self, run_dir: Path, adapters: Mapping[PilotArm, Mapping[str, Any]]) -> list[Path]:
        return [run_dir / adapters[arm]["gguf"] for arm in sorted(adapters)]

    def gate(
        self, adapters: Mapping[PilotArm, Mapping[str, Any]], workdir: Path, limits: Limits
    ) -> dict[str, Any]:
        """The Phase 5 qualification flow on real weights with frozen Q8_0 thresholds."""
        if self.config.device == "cuda":
            native_result = self._native_gate(adapters, workdir)
            if not self.config.quantized:
                return native_result
            quantized = self._quantized_gate(adapters, workdir)
            if all(item["passed"] for item in quantized["arms"].values()):
                for arm, item in quantized["arms"].items():
                    item["development_loss"] = native_result["arms"][arm]["development_loss"]
                return quantized
            return {**native_result, "quantized_qualification": quantized}
        return self._quantized_gate(adapters, workdir)

    def _quantized_gate(
        self, adapters: Mapping[PilotArm, Mapping[str, Any]], workdir: Path
    ) -> dict[str, Any]:
        peft = import_module("peft")
        config = self.config
        native = PRIMARY_PROFILE.native
        thresholds = Q8_0_SERVING_THRESHOLDS
        run_dir = workdir.parents[1]
        names = {arm: arm_slug(arm) for arm in sorted(adapters)}
        tokenizer, model = load_local(
            config.snapshot,
            native,
            **({"device": "cuda", "precision": "fp32"} if config.device == "cuda" else {}),
        )
        sequences = gate_sequences(tokenizer)
        for items in sequences.values():
            screen_fixed_sequences(tokenizer, items, native.candidate.eos)
        base_arms = (PilotArm.A, *sorted(adapters))
        native_base: dict[PilotArm, list[TokenScores]] = {}
        native_adapter: dict[PilotArm, list[TokenScores]] = {}
        native_greedy: dict[PilotArm, tuple[list[int], tuple[float, ...]]] = {}

        def tf(engine: Any, items: Sequences) -> list[TokenScores]:
            return [native_teacher_forced(engine, prefix, target) for prefix, target in items]

        def greedy(engine: Any, prefix: list[int]) -> tuple[list[int], tuple[float, ...]]:
            tokens = _generate(engine, tokenizer, native, prefix, max_new_tokens=GREEDY_TOKENS)[
                "token_ids"
            ]
            return tokens, native_teacher_forced(engine, prefix, tokens).margins

        if adapters:
            first, *rest = sorted(adapters)
            wrapped = peft.PeftModel.from_pretrained(
                model, str(run_dir / adapters[first]["peft"]), adapter_name=names[first]
            )
            for arm in rest:
                wrapped.load_adapter(str(run_dir / adapters[arm]["peft"]), adapter_name=names[arm])
            wrapped.eval()
            with wrapped.disable_adapter():
                for arm in base_arms:
                    native_base[arm] = tf(wrapped, sequences[arm])
                native_greedy[PilotArm.A] = greedy(wrapped, sequences[PilotArm.A][0][0])
            for arm in sorted(adapters):
                wrapped.set_adapter(names[arm])
                native_adapter[arm] = tf(wrapped, sequences[arm])
                native_greedy[arm] = greedy(wrapped, sequences[arm][0][0])
            del wrapped
        else:
            model.eval()
            native_base[PilotArm.A] = tf(model, sequences[PilotArm.A])
            native_greedy[PilotArm.A] = greedy(model, sequences[PilotArm.A][0][0])
        del model
        gc.collect()

        profile = self._profile(adapters) if adapters else None
        files = self._files(run_dir, adapters)
        served_base: dict[PilotArm, list[TokenScores]] = {}
        served: dict[PilotArm, list[TokenScores]] = {}
        repeat: dict[PilotArm, list[TokenScores]] = {}
        cross: dict[PilotArm, list[TokenScores]] = {}
        isolation: dict[str, bool] = {}
        rss: dict[str, int] = {}

        def score(engine: AdapterGguf, items: Sequences, name: str | None) -> list[TokenScores]:
            return [engine.teacher_forced(prefix, target, name) for prefix, target in items]

        a_items = sequences[PilotArm.A]
        if profile is None:
            raise RunRefusedError("no trained adapter is available to gate")
        with open_adapter_gguf(
            config.snapshot,
            config.gguf,
            files,
            config.llama_binary,
            profile,
            attach=False,
            tokenizer_device=config.device,
        ) as control:
            control_scores = score(control, a_items, None)
            control_greedy = control.complete(a_items[0][0], GREEDY_TOKENS, None)["token_ids"]
            rss["control_scoring"] = control.peak_rss_bytes()
        with open_adapter_gguf(
            config.snapshot,
            config.gguf,
            files,
            config.llama_binary,
            profile,
            tokenizer_device=config.device,
        ) as engine:
            for arm in sorted(adapters):
                served[arm] = score(engine, sequences[arm], names[arm])
                cross[arm] = score(engine, a_items, names[arm])
            for arm in base_arms:
                served_base[arm] = score(engine, sequences[arm], None)
            unscaled = score(replace(engine, attached=False), a_items, None)
            for arm in sorted(adapters):
                repeat[arm] = score(engine, sequences[arm], names[arm])
            rss["scoring"] = engine.peak_rss_bytes()
        isolation["zero_scale_equals_base_only_server"] = scores_identical(
            served_base[PilotArm.A], control_scores
        )
        isolation["omitted_lora_field_equals_base_only_server"] = scores_identical(
            unscaled, control_scores
        )
        isolation["repeat_scoring_identical"] = all(
            scores_identical(served[arm], repeat[arm]) for arm in adapters
        )
        pairs = [(a, b) for a in sorted(adapters) for b in sorted(adapters) if a < b]
        isolation["adapters_differ_from_each_other"] = all(
            max_abs_difference(cross[a], cross[b]) > thresholds.max_abs_logprob for a, b in pairs
        )
        isolation["adapter_changes_served_output"] = all(
            max_abs_difference(served[arm], served_base[arm]) > thresholds.max_abs_logprob
            for arm in adapters
        )
        greedy_out: dict[PilotArm, dict[str, Any]] = {}
        deadline: dict[PilotArm, dict[str, Any]] = {}
        with open_adapter_gguf(
            config.snapshot,
            config.gguf,
            files,
            config.llama_binary,
            profile,
            tokenizer_device=config.device,
        ) as engine:
            for arm in base_arms:
                name = None if arm is PilotArm.A else names[arm]
                prefix = sequences[arm][0][0]
                first_run = engine.complete(prefix, GREEDY_TOKENS, name)["token_ids"]
                again = engine.complete(prefix, GREEDY_TOKENS, name)["token_ids"]
                tokens, margins = native_greedy[arm]
                greedy_out[arm] = {
                    **greedy_agreement(
                        tokens, first_run, margins, native.candidate.eos, thresholds
                    ),
                    "repeat_identical": first_run == again,
                }
                if arm is PilotArm.A:
                    isolation["zero_scale_greedy_equals_base_only_server"] = (
                        first_run == control_greedy
                    )
                longest = max((p for p, _ in sequences[arm]), key=len)
                probe_prompt = (longest * (native.prompt_limit // len(longest) + 1))[
                    : native.prompt_limit
                ]
                probe = engine.complete(
                    probe_prompt, REASON_DEADLINE_GATE.cap_tokens, name, length_probe=True
                )
                deadline[arm] = canonical_data(
                    REASON_DEADLINE_GATE.evaluate(
                        probe["decode_tokens_per_second"],
                        probe["prompt_seconds"],
                        probe["wall_seconds"],
                    )
                )  # type: ignore[assignment]
            rss["serving"] = engine.peak_rss_bytes()
        isolation_ok = all(isolation.values())

        def finite(scores: Sequence[TokenScores]) -> bool:
            return all(math.isfinite(value) for item in scores for value in item.logprobs)

        arms: dict[str, Any] = {}
        for arm in base_arms:
            if arm is PilotArm.A:
                equivalence = compare_scores(
                    native_base[PilotArm.A], served_base[PilotArm.A], thresholds
                )
                discriminating = True
                scores_finite = finite(served_base[PilotArm.A])
            else:
                equivalence = compare_scores(native_adapter[arm], served[arm], thresholds)
                discriminating = adapter_is_discriminating(
                    native_base[arm], native_adapter[arm], thresholds
                )
                scores_finite = finite(served[arm]) and finite(repeat[arm])
            checks = {
                "equivalence": equivalence.passed,
                "discriminating": discriminating,
                "greedy": bool(greedy_out[arm]["passed"]),
                "greedy_repeat_identical": bool(greedy_out[arm]["repeat_identical"]),
                "deadline": bool(deadline[arm]["passed"]),
                "finite": scores_finite,
                "isolation": isolation_ok,
            }
            arms[arm.value] = {
                "passed": all(checks.values()),
                "checks": checks,
                "equivalence": canonical_data(equivalence),
                "greedy": greedy_out[arm],
                "deadline": deadline[arm],
                "sequences": len(sequences[arm]),
                "target_tokens": sum(len(t) for _, t in sequences[arm]),
            }
        return {
            "profile_identity": profile.identity,
            "evaluation_runtime": "q8_0",
            "thresholds": canonical_data(thresholds),
            "deadline_gate": canonical_data(REASON_DEADLINE_GATE),
            "isolation": isolation,
            "server_peak_rss_bytes": rss,
            "arms": arms,
        }

    def calibrate(self, limits: Limits) -> dict[str, Any]:
        """Length probe on a public C04 prefix, outside the 80 development slots."""
        torch = import_module("torch")
        native = PRIMARY_PROFILE.native
        started = time.monotonic()
        tokenizer, model = load_local(self.config.snapshot, native, device="cuda")
        model_load_seconds = time.monotonic() - started
        prefix = gate_sequences(tokenizer)[PilotArm.A][0][0]
        prompt = (prefix * (native.prompt_limit // len(prefix) + 1))[: native.prompt_limit]
        out = _generate(
            model,
            tokenizer,
            native,
            prompt,
            max_new_tokens=limits.generation_cap_tokens,
            smoke_minimum=limits.generation_cap_tokens,
        )
        first = out["first_token_seconds"]
        rate = max(0, len(out["token_ids"]) - 1) / max(1e-9, out["seconds"] - first)
        gate = REASON_DEADLINE_GATE.evaluate(rate, first, out["seconds"])
        gate["passed"] = gate["passed"] and len(out["token_ids"]) == limits.generation_cap_tokens
        return {
            "deadline_gate": cast(dict[str, Any], canonical_data(gate)),
            "wall_seconds": out["seconds"],
            "new_tokens": len(out["token_ids"]),
            "model_load_seconds": model_load_seconds,
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
        }

    @contextmanager
    def _native_server(
        self, run_dir: Path, adapters: Mapping[PilotArm, Mapping[str, Any]]
    ) -> Iterator[_NativeServer]:
        tokenizer, base = load_local(self.config.snapshot, PRIMARY_PROFILE.native, device="cuda")
        model = base
        if adapters:
            peft = import_module("peft")
            for arm, receipt in sorted(adapters.items()):
                directory = run_dir / receipt["peft"]
                if any(
                    digest(directory / name) != receipt["peft_sha256"][name]
                    for name in _ADAPTER_FILES
                ):
                    raise RunRefusedError("native adapter files differ from the checkpoint receipt")
                if model is base:
                    model = peft.PeftModel.from_pretrained(base, directory, adapter_name=arm.value)
                else:
                    model.load_adapter(directory, adapter_name=arm.value)
        model.eval()
        try:
            yield _NativeServer(tokenizer, model, bool(adapters))
        finally:
            del model, base
            gc.collect()

    def _native_gate(
        self, adapters: Mapping[PilotArm, Mapping[str, Any]], workdir: Path
    ) -> dict[str, Any]:
        # Compare reloaded native scores and greedy outputs before using this common runtime.
        run_dir = workdir.parents[1]
        arms = (PilotArm.A, *sorted(adapters))
        first: dict[PilotArm, tuple[list[TokenScores], list[int]]] = {}
        results = {}
        with self._native_server(run_dir, adapters) as server:
            sequences = gate_sequences(server.tokenizer)
            for arm in arms:
                first[arm] = server.signature(arm, sequences[arm])
        del server
        import_module("torch").cuda.empty_cache()
        with self._native_server(run_dir, adapters) as server:
            for arm in arms:
                scores, greedy = server.signature(arm, sequences[arm])
                old_scores, old_greedy = first[arm]
                checks = {
                    "teacher_forced_reload_exact": scores_identical(scores, old_scores),
                    "greedy_reload_exact": greedy == old_greedy,
                }
                with server._activate(arm):
                    prompt_items = [
                        (build_prompt(case.task, InferenceArm.DIRECT), case.worked_solutions[0])
                        for case in development_cases()
                    ]
                    losses = {}
                    for label, encode in (
                        ("typed_answer", ARMS[PilotArm.B].encode),
                        ("answer_first_worked", _c04_worked),
                    ):
                        assert encode is not None
                        dev = [
                            native_teacher_forced(
                                server.model,
                                *aligned_target(
                                    server.tokenizer,
                                    PRIMARY_PROFILE.native,
                                    prompt,
                                    encode(solution),
                                ),
                            )
                            for prompt, solution in prompt_items
                        ]
                        tokens = sum(len(item.target) for item in dev)
                        losses[label] = {
                            "cases": len(dev),
                            "target_tokens": tokens,
                            "loss_per_supervised_token": (
                                -sum(sum(item.logprobs) for item in dev) / tokens
                            ),
                        }
                    if arm is not PilotArm.A:
                        with server.model.disable_adapter():
                            off = [
                                native_teacher_forced(server.model, prefix, target)
                                for prefix, target in sequences[arm]
                            ]
                        checks["adapter_changes_native_scores"] = (
                            max_abs_difference(scores, off) > 0
                        )
                results[arm.value] = {
                    "passed": all(checks.values()),
                    "checks": checks,
                    "development_loss": losses,
                }
        return {
            "profile_identity": canonical_hash(cuda_runtime_identity()),
            "evaluation_runtime": "native-cuda",
            "arms": results,
        }

    # -- free generation ----------------------------------------------------------------

    @contextmanager
    def serving(
        self,
        run_dir: Path,
        gate: Mapping[str, Any],
        adapters: Mapping[PilotArm, Mapping[str, Any]],
    ) -> Iterator[Server]:
        """The exact gated profile: every gated adapter loaded at scale 0, one active."""
        if gate.get("evaluation_runtime") == "native-cuda":
            identity = canonical_hash(cuda_runtime_identity())
            if gate["profile_identity"] != identity:
                raise RunRefusedError("native runtime differs from the gated profile")
            with self._native_server(run_dir, adapters) as server:
                yield server
            return
        profile = self._profile(adapters)
        if profile.identity != gate["profile_identity"]:
            raise RunRefusedError("serving profile differs from the gated profile")
        names: dict[PilotArm, str | None] = {arm: arm_slug(arm) for arm in adapters}
        names[PilotArm.A] = None
        config = self.config
        with open_adapter_gguf(
            config.snapshot,
            config.gguf,
            self._files(run_dir, adapters),
            config.llama_binary,
            profile,
            tokenizer_device=config.device,
        ) as engine:
            yield _Server(engine, names)
