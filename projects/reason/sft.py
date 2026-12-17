"""Target-only Reason SFT through the shared deterministic LoRA training loop."""

from __future__ import annotations

import json
import os
import shutil
import stat
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any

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
from projects.reason.local_profile import Profile, aligned_target, cuda_runtime_identity, load_local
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

if TYPE_CHECKING:
    from projects.reason.pilot_experiment import PilotArm, PilotRow

SFT_VERSION = "reason-sft/1.0.0"
CHECKPOINTED_SFT_VERSION = "reason-sft-checkpointed/1.0.0"
PILOT_SFT_VERSION = "reason-sft-pilot-singleton/1.0.0"
# The owner-approved digest of the frozen RES-947 pilot plan (``pilot_experiment.frozen_plan``
# under the pinned native tokenizer). Every pilot checkpoint identity carries it.
PILOT_PLAN_SHA256 = "sha256:46c19823e3b688c723e8ba77d604242345ed3ac11fc9b286824cf8f92a7bd795"
PILOT_TRAIN_DIRECTORY = "pilot-train"
# Exact public C12 TRAIN bytes independently reproduced under the frozen pilot plan.
_CUDA_TRAIN_DIGESTS = {
    "B-steps-first-answer-only": "9a63c91dc936b497507d7b3015c153085d1a05ebc2775c270569785ebd0c5634",
    "C-c04-answer-first-worked": "42fb65eb061b5808c8622ba9ecabd7dc1a486a4a8b25a62402faf120a57a8dd6",
    "D-steps-first-worked": "4d5a5810f2037ff9b6574fa37366e42aa809df2c43b267fa5573d5ba810bed8b",
    "E-compact-worked": "e864c43e506a1e546372abed791d72984d02233edcb50aa1342eef92cf042336",
    "F-compact-answer-only": "2f7f83917724055d77d20460999571c653eaf025fbdd503b21140fb52ab41855",
}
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


@dataclass(frozen=True, slots=True)
class PilotSftConfig(CheckpointedSftConfig):
    """The frozen RES-947 pilot schedule: one epoch of singleton updates in the matched order.

    Every field is fixed by the frozen plan. ``batch_tokens`` equals the C05 context limit and
    only bounds each single example; it never joins examples.
    """

    epochs: int = 1
    batch_tokens: int = 4096
    seed: int = 943
    learning_rate: float = 0.0002

    def __post_init__(self) -> None:
        SftConfig.__post_init__(self)
        if (self.epochs, self.batch_tokens, self.seed, self.learning_rate) != (
            1,
            4096,
            943,
            0.0002,
        ):
            raise ValueError("the pilot configuration is fixed by the frozen plan")


@dataclass(frozen=True, slots=True)
class CudaPilotSftConfig(PilotSftConfig):
    """Opt in to the pinned native CUDA pilot profile."""


DEFAULT_CONFIG = SftConfig()
DEFAULT_PILOT_CONFIG = PilotSftConfig()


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
    spec: dict[str, Any] = {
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
    # Only the pilot opts in, so every historical specification hash is unchanged.
    if isinstance(config, PilotSftConfig):
        spec["adaptation"]["optimizer"]["schedule"] = lora.SINGLETON_SCHEDULE
    return spec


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
    deadline: float = float("inf"),
) -> dict[str, Any]:
    import torch  # type: ignore[import-not-found]

    cuda = isinstance(config, CudaPilotSftConfig)
    device = "cuda" if cuda else "cpu"
    if (not cuda and torch.version.cuda is not None) or any(
        p.device.type != device for p in base.parameters()
    ):
        raise ValueError("Reason SFT model does not match its requested training device")
    _require_deadline(deadline)
    spec = _spec(config)
    if cuda:
        runtime = cuda_runtime_identity()
        spec["cuda_precision"] = runtime["precision"]
        identity = {**identity, "cuda_execution_profile": canonical_hash(runtime)}
    plan = lora.batches(data, spec)
    identity = {
        **identity,
        "training_protocol": PILOT_SFT_VERSION
        if isinstance(config, PilotSftConfig)
        else CHECKPOINTED_SFT_VERSION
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
    if cuda:
        torch.cuda.manual_seed_all(config.seed)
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

    checkpoint_seconds = 0.0
    restore_seconds = 0.0

    def on_save(_path: Path, _cursor: int, seconds: float) -> None:
        nonlocal checkpoint_seconds
        checkpoint_seconds = max(checkpoint_seconds, seconds)

    def on_restore(seconds: float) -> None:
        nonlocal restore_seconds
        restore_seconds = seconds

    result = lora.fit(
        model,
        data,
        spec,
        output,
        identity,
        deadline=deadline,
        emit=log,
        resumed=restored,
        stop_at=stop_at,
        post_save=on_save if cuda else None,
        on_restore=on_restore if cuda else None,
    )
    if cuda:
        result.update(
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
            checkpoint_seconds=checkpoint_seconds,
            restore_seconds=restore_seconds,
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


def _require_deadline(deadline: float) -> None:
    """An absolute ``time.monotonic()`` deadline; ``inf`` keeps the historical behaviour."""
    if type(deadline) is not float or deadline != deadline:
        raise ValueError("training deadline must be a monotonic float or infinity")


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
    deadline: float = float("inf"),
    emit: Callable[[dict[str, Any]], None] = lambda _: None,
) -> dict[str, Any]:
    """Fit an exact C04 TRAIN arm for an owner-authorized development run."""
    if isinstance(config, PilotSftConfig):
        raise ValueError("the singleton pilot schedule is available only through train_pilot")
    _require_deadline(deadline)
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
        deadline=deadline,
    )


# --- RES-947 pilot: exact internal admission of the five original synthetic TRAIN shards -------


def _audit_pilot_rows(rows: Sequence[PilotRow]) -> None:
    """Fail closed unless the rows are exactly the public pilot TRAIN inventory.

    Development identities (pilot and C04) are rebuilt from their public generators. The
    qualification reserve is never generated: only public identities are checked, namely the
    pilot scenario version, the ``synthetic-c12-`` case namespace and the sealed generator's
    reserved family and structure names.
    """
    from projects.reason.pilot_curriculum import PILOT_VERSION, RESERVED_NAMES, pilot_cases

    def key(case: Environment) -> str:
        return _digest(build_prompt(case.task, InferenceArm.DIRECT).encode())

    held_out = (*pilot_cases("development"), *development_cases())
    case_ids = [row.case_id for row in rows]
    keys = [row.key for row in rows]
    if set(case_ids) & {case.task.id for case in held_out} or set(keys) & {
        key(case) for case in held_out
    }:
        raise ValueError("development material cannot enter pilot training")
    train = {case.task.id: case for case in pilot_cases("train")}
    if (
        len(set(case_ids)) != len(case_ids)
        or len(set(keys)) != len(keys)
        or set(case_ids) != set(train)
    ):
        raise ValueError("pilot training rows must be exactly the pilot TRAIN inventory")
    for row in rows:
        case = train[row.case_id]
        scenario = case.scenario
        if (
            scenario.version != PILOT_VERSION
            or {scenario.family, scenario.archetype} & RESERVED_NAMES
            or not row.case_id.startswith("synthetic-c12-")
            or row.key != key(case)
        ):
            raise ValueError("qualification or non-pilot material cannot enter pilot training")


def _admit_pilot_rows(
    bundle: Path, arm: PilotArm, *, cuda: bool = False
) -> tuple[tuple[PilotRow, ...], str]:
    """Rebuild, verify and byte-compare one trained pilot arm's TRAIN shard; no grant path."""
    from projects.reason import pilot_experiment as pilot
    from projects.reason.pilot_curriculum import audit_pilot

    if not isinstance(arm, pilot.PilotArm) or not pilot.ARMS[arm].trained:
        raise ValueError("pilot training accepts only a trained registered pilot arm (B-F)")
    _outside_repository(bundle, REPOSITORY)
    part = bundle / PILOT_TRAIN_DIRECTORY
    shard = part / f"{arm.value}.jsonl"
    expected_rows = pilot.training_rows(arm)
    expected = pilot.shard_bytes(expected_rows)
    if bundle.is_symlink() or part.is_symlink() or shard.is_symlink() or not shard.is_file():
        raise ValueError("expected an exact regular pilot train shard")
    try:
        fd = os.open(shard, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        raise ValueError("expected an exact regular pilot train shard") from exc
    with os.fdopen(fd, "rb") as stream:
        status = os.fstat(stream.fileno())
        if not stat.S_ISREG(status.st_mode) or status.st_size != len(expected):
            raise ValueError("expected an exact regular pilot train shard")
        raw = stream.read(len(expected) + 1)
    if raw != expected:
        raise ValueError("pilot train bytes differ from the verified arm")
    content_digest = _digest(expected)
    if cuda and content_digest != f"sha256:{_CUDA_TRAIN_DIGESTS.get(arm.value)}":
        raise ValueError("pilot TRAIN bytes differ from the authorized CUDA shard")
    audit_pilot()
    _audit_pilot_rows(expected_rows)
    return expected_rows, content_digest


def _require_pilot_config(config: PilotSftConfig) -> dict[str, Any]:
    from projects.reason import pilot_experiment as pilot

    spec = _spec(config)
    optimizer = spec["adaptation"]["optimizer"]
    if (
        type(config) not in (PilotSftConfig, CudaPilotSftConfig)
        or optimizer.get("schedule") != lora.SINGLETON_SCHEDULE
        or (optimizer["seed"], optimizer["learning_rate"], optimizer["epochs"])
        != (pilot.TRAINING_SEED, pilot.LEARNING_RATE, pilot.EPOCHS)
        or optimizer["seed"] != pilot.ORDER_SEED
        or not spec["gradient_checkpointing"]
    ):
        raise ValueError("the pilot path requires the frozen singleton configuration")
    return spec


def write_pilot_shards(output: Path) -> dict[str, Any]:
    """Write the five verified pilot TRAIN shards and a manifest into a fresh private directory."""
    from projects.reason import pilot_experiment as pilot
    from projects.reason.pilot_curriculum import PILOT_VERSION, audit_pilot

    _outside_repository(output, REPOSITORY)
    audit_pilot()
    files: dict[str, bytes] = {}
    shards: dict[str, Any] = {}
    for arm, spec in pilot.ARMS.items():
        if not spec.trained:
            continue
        rows = pilot.training_rows(arm)
        _audit_pilot_rows(rows)
        data = pilot.shard_bytes(rows)
        files[f"{PILOT_TRAIN_DIRECTORY}/{arm.value}.jsonl"] = data
        shards[arm.value] = {
            "sha256": _digest(data),
            "bytes": len(data),
            "rows": len(rows),
            "representation": spec.representation,
            "target": spec.target.value,
        }
    manifest = {
        "curriculum": PILOT_VERSION,
        "experiment": pilot.EXPERIMENT_VERSION,
        "frozen_plan_sha256": PILOT_PLAN_SHA256,
        "split": "train",
        "shards": shards,
        "authority": "original internally generated synthetic pilot TRAIN; development only",
    }
    files[f"{PILOT_TRAIN_DIRECTORY}/manifest.json"] = _json(manifest) + b"\n"
    # A fresh private directory is the publication boundary, as for the C04 bundle.
    output.mkdir(mode=0o700)
    (output / PILOT_TRAIN_DIRECTORY).mkdir(mode=0o700)
    for relative, data in files.items():
        fd = os.open(output / relative, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
    return manifest


def train_pilot(
    snapshot: Path,
    bundle: Path,
    output: Path,
    *,
    arm: PilotArm,
    config: PilotSftConfig = DEFAULT_PILOT_CONFIG,
    grant: bytes | None = None,
    resume: ResumeCheckpoint | None = None,
    stop_at: int | None = None,
    deadline: float = float("inf"),
    emit: Callable[[dict[str, Any]], None] = lambda _: None,
) -> dict[str, Any]:
    """Fit one trained pilot arm with the frozen singleton schedule (owner-authorized RES-947).

    CUDA applies the internal admission path only to the five pinned original TRAIN shards.
    """
    from projects.reason import pilot_experiment as pilot
    from projects.reason.pilot_curriculum import PILOT_VERSION

    _require_deadline(deadline)
    if type(config) not in (PilotSftConfig, CudaPilotSftConfig):
        raise ValueError("unsupported pilot training configuration")
    spec = _require_pilot_config(config)
    cuda = isinstance(config, CudaPilotSftConfig)
    rows, content_digest = _admit_pilot_rows(bundle, arm, cuda=cuda)
    if cuda:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if grant is not None:
            from projects.reason.pilot_admission import authorize_pilot_shard

            authorize_pilot_shard(arm, pilot.shard_bytes(rows), grant)
    _outside_repository(output, REPOSITORY)
    order = pilot.matched_order(len(rows), pilot.ORDER_SEED)
    profile = PRIMARY_PROFILE.native
    tokenizer, base = load_local(
        snapshot,
        profile,
        **({"device": "cuda"} if cuda else {}),
    )
    data = _collate(tokenizer, profile, tuple(_Row(r.key, r.prompt, r.target) for r in rows))
    if lora.batches(data, spec) != [[index] for index in order]:
        raise ValueError("pilot schedule differs from the frozen singleton matched order")
    arm_spec = pilot.ARMS[arm]
    return _fit(
        base,
        data,
        config,
        output,
        {
            "native_initialization": canonical_hash(profile.candidate),
            "token_profile": profile.identity,
            "corpus_version": PILOT_VERSION,
            "experiment_version": pilot.EXPERIMENT_VERSION,
            "frozen_plan_sha256": PILOT_PLAN_SHA256,
            "corpus_arm": arm.value,
            "representation": arm_spec.representation,
            "target": arm_spec.target.value,
            "corpus_sha256": content_digest,
            "schedule": lora.SINGLETON_SCHEDULE,
            "example_order": canonical_hash([rows[index].key for index in order]),
            "admission": (
                "res416-live-exact-bytes"
                if cuda and grant is not None
                else "exact-internal-c12-pilot-train"
            ),
        },
        stop_at=stop_at,
        resume=resume,
        emit=emit,
        deadline=deadline,
    )
