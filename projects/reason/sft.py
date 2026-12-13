"""Target-only Reason SFT through the shared deterministic LoRA training loop."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from pathlib import Path
from typing import Any

from dynamislm.serialization import canonical_hash
from dynamislm.training_data.admission import (
    Purpose,
    Request,
    Source,
    SourceClass,
    authorize_training_bytes,
)
from projects.action.inference.a03_model_core import digest
from projects.action.training import a02_v3_training as lora
from projects.reason.environments import Environment
from projects.reason.gguf_profile import PRIMARY_PROFILE
from projects.reason.inference_protocol import InferenceArm, build_prompt
from projects.reason.local_profile import Profile, aligned_target, load_local
from projects.reason.supervision import VERSION as CORPUS_VERSION
from projects.reason.supervision import (
    Partition,
    _digest,
    _json,
    _outside_repository,
    _targets,
    audit_isolation,
)
from projects.reason.supervision_structures import (
    development_cases,
    require_public_case,
    training_cases,
    verify_case,
)

SFT_VERSION = "reason-sft/1.0.0"
CHECKPOINTED_SFT_VERSION = "reason-sft-checkpointed/1.0.0"
REPOSITORY = Path(__file__).resolve().parents[2]


class SupervisionArm(StrEnum):
    ANSWER_ONLY = "answer-only"
    WORKED = "worked"


@dataclass(frozen=True, slots=True)
class SftConfig:
    epochs: int = 1
    batch_tokens: int = 4096
    seed: int = 942
    learning_rate: float = 0.0002

    def __post_init__(self) -> None:
        if (
            type(self.epochs) is not int
            or self.epochs <= 0
            or type(self.batch_tokens) is not int
            or self.batch_tokens <= 0
            or type(self.seed) is not int
            or not 0 <= self.seed < 2**32
            or type(self.learning_rate) not in (int, float)
            or not isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("invalid Reason SFT configuration")


@dataclass(frozen=True, slots=True)
class CheckpointedSftConfig(SftConfig):
    """Opt in to the shared non-reentrant checkpointing path."""


DEFAULT_CONFIG = SftConfig()


@dataclass(frozen=True, slots=True)
class ResumeCheckpoint:
    """An owner-retained checkpoint and its exact SHA-256 from an earlier run."""

    path: Path
    sha256: str


@dataclass(frozen=True, slots=True)
class _Row:
    key: str
    prompt: str
    target: str


def _reviewed_rows() -> dict[SupervisionArm, tuple[_Row, ...]]:
    def encode(case: Environment) -> tuple[_Row, _Row]:
        require_public_case(case)
        candidate = case.worked_solutions[0]
        verify_case(case, candidate)
        prompt = build_prompt(case.task, InferenceArm.DIRECT)
        key = _digest(prompt.encode())
        answer, worked = _targets(candidate)
        return _Row(key, prompt, _json(answer).decode()), _Row(key, prompt, _json(worked).decode())

    answer_rows, worked_rows = zip(*(encode(case) for case in training_cases()), strict=True)
    if len({row.key for row in answer_rows}) != len(answer_rows):
        raise ValueError("C04 training requires distinct problem identities")
    return {SupervisionArm.ANSWER_ONLY: answer_rows, SupervisionArm.WORKED: worked_rows}


def _shard_bytes(rows: Sequence[_Row]) -> bytes:
    return b"".join(
        _json({"key": row.key, "prompt": json.loads(row.prompt), "target": json.loads(row.target)})
        + b"\n"
        for row in rows
    )


def _admit_rows(
    bundle: Path, arm: SupervisionArm, grant: bytes | None, split: str
) -> tuple[tuple[_Row, ...], str]:
    if split != "train" or not isinstance(arm, SupervisionArm):
        raise ValueError("Reason SFT accepts only a registered arm from the C04 train split")
    _outside_repository(bundle, REPOSITORY)
    part = bundle / "train"
    shard = part / f"{arm.value}.jsonl"
    expected_rows = _reviewed_rows()[arm]
    expected = _shard_bytes(expected_rows)
    if (
        bundle.is_symlink()
        or part.is_symlink()
        or shard.is_symlink()
        or not shard.is_file()
        or shard.stat().st_size != len(expected)
    ):
        raise ValueError("expected an exact regular C04 train shard")
    with shard.open("rb") as stream:
        raw = stream.read(len(expected) + 1)
    source = Source(
        f"reason-c04-original-synthetic-train-{arm.value}",
        CORPUS_VERSION,
        _digest(expected),
        SourceClass.INSTRUCTION,
    )
    request = Request(source, Purpose.SFT, ("serialize original authored synthetic work",))
    if raw != expected:
        raise ValueError("C04 train bytes differ from the verified arm")
    if grant is None:
        audit_isolation(
            (Partition("train", training_cases()), Partition("development", development_cases()))
        )
    elif authorize_training_bytes(request, raw, grant) != expected:
        raise ValueError("C04 train bytes differ from the verified arm")
    return expected_rows, source.content_sha256


def _collate(
    tokenizer: Any, profile: Profile, rows: Sequence[_Row]
) -> tuple[lora.TokenExample, ...]:
    """Lower C04 pairs to unpadded examples with an explicit first-target offset."""
    out = []
    for row in rows:
        prefix, target = aligned_target(tokenizer, profile, row.prompt, row.target)
        if profile.candidate.pad in prefix or profile.candidate.pad in target:
            raise ValueError("padding tokens cannot enter Reason training examples")
        out.append(lora.TokenExample(prefix + target, len(prefix), row.key))
    return tuple(out)


def _spec(config: SftConfig) -> dict[str, Any]:
    # These are Reason settings. Action's historical specification is never loaded.
    return {
        "adaptation": {
            "lora": {
                "rank": 4,
                "alpha": 8,
                "dropout": 0.05,
                "target_modules": ["q_proj", "v_proj"],
            },
            "optimizer": {
                "epochs": config.epochs,
                "batch_tokens": config.batch_tokens,
                "seed": config.seed,
                "learning_rate": config.learning_rate,
                "warmup_ratio": 0.0,
            },
        },
        "optimizer": {"betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01},
        "max_grad_norm": 1.0,
        "gradient_checkpointing": isinstance(config, CheckpointedSftConfig),
        "loss_scaler_initial_scale": 128.0,
        "checkpoint_interval_steps": 1,
        "first_step_bound_seconds": 120.0,
    }


def _fit(
    base: Any,
    data: tuple[lora.TokenExample, ...],
    config: SftConfig,
    output: Path,
    identity: dict[str, str],
    *,
    stop_at: int | None,
    resume: ResumeCheckpoint | None,
    emit: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    import torch  # type: ignore[import-not-found]

    if torch.version.cuda is not None or any(p.device.type != "cpu" for p in base.parameters()):
        raise ValueError("Reason SFT requires the CPU-only training profile")
    spec = _spec(config)
    plan = lora.batches(data, spec)
    identity = {
        **identity,
        "training_protocol": CHECKPOINTED_SFT_VERSION
        if spec["gradient_checkpointing"]
        else SFT_VERSION,
        "training_tokens": canonical_hash(tuple((row.id, row.ids, row.start) for row in data)),
        "training_config": canonical_hash(config),
        "cpu_threads": str(torch.get_num_threads()),
        "cpu_interop_threads": str(torch.get_num_interop_threads()),
    }
    if stop_at is not None and (type(stop_at) is not int or not 0 <= stop_at <= len(plan)):
        raise ValueError("stop cursor is outside the Reason schedule")
    output.mkdir(mode=0o700)
    restored = None
    if resume is not None:
        _outside_repository(resume.path, REPOSITORY)
        if resume.path.is_symlink() or not resume.path.is_file():
            raise ValueError("Reason checkpoint must be a regular archive")
        archive = output / "resume-input.tar"
        shutil.copyfile(resume.path, archive)
        if digest(archive) != resume.sha256:
            raise ValueError("Reason checkpoint digest differs from the retained receipt")
        restored = output / "restored"
        lora.unpack(archive, restored)
        archive.unlink()
        prior = json.loads((restored / "metadata.json").read_bytes())
        if prior.get("identity") != identity:
            raise ValueError("Reason checkpoint training identity differs")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(config.seed)
    model = lora.attach(base, spec, restored)

    def counts(start: int, end: int) -> dict[str, int]:
        seen = [data[index] for batch in plan[start:end] for index in batch]
        return {
            "example_exposures": len(seen),
            "input_tokens": sum(len(row.ids) - 1 for row in seen),
            "supervised_tokens": sum(len(row.ids) - row.start for row in seen),
            "optimizer_updates": end - start,
        }

    def log(event: dict[str, Any]) -> None:
        cursor = event["step"]
        emit({**event, **counts(cursor - 1, cursor)})

    result = lora.fit(
        model,
        data,
        spec,
        output,
        identity,
        deadline=float("inf"),
        emit=log,
        resumed=restored,
        stop_at=stop_at,
    )
    total = counts(0, result["next_step"])
    if total["supervised_tokens"] != result["target_tokens"]:
        raise ValueError("shared training supervised-token count differs from the Reason plan")
    metrics = {
        **result,
        **total,
        "this_session": counts(
            result["next_step"] - result["steps_this_session"], result["next_step"]
        ),
    }
    pending = output / "metrics.writing.json"
    pending.write_bytes(_json(metrics) + b"\n")
    pending.replace(output / "metrics.json")
    return metrics


def train(
    snapshot: Path,
    bundle: Path,
    output: Path,
    *,
    arm: SupervisionArm,
    grant: bytes | None = None,
    config: SftConfig = DEFAULT_CONFIG,
    split: str = "train",
    resume: ResumeCheckpoint | None = None,
    stop_at: int | None = None,
    emit: Callable[[dict[str, Any]], None] = lambda _: None,
) -> dict[str, Any]:
    """Fit an exact C04 TRAIN arm for an owner-authorized development run."""
    rows, content_digest = _admit_rows(bundle, arm, grant, split)
    _outside_repository(output, REPOSITORY)
    profile = PRIMARY_PROFILE.native
    tokenizer, base = load_local(snapshot, profile)
    data = _collate(tokenizer, profile, rows)
    return _fit(
        base,
        data,
        config,
        output,
        {
            "native_initialization": canonical_hash(profile.candidate),
            "token_profile": profile.identity,
            "corpus_version": CORPUS_VERSION,
            "corpus_arm": arm.value,
            "corpus_sha256": content_digest,
            **(
                {"admission": "exact-internal-c04-train"}
                if grant is None
                else {"grant_sha256": _digest(grant)}
            ),
        },
        stop_at=stop_at,
        resume=resume,
        emit=emit,
    )
