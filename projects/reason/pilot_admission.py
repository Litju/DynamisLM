"""Apply live RES-416 grants to the verified original C12 TRAIN bytes."""

from dynamislm.training_data import Purpose, Request, Source, SourceClass, authorize_training_bytes
from projects.reason.pilot_curriculum import PILOT_VERSION
from projects.reason.pilot_experiment import PilotArm
from projects.reason.supervision import _digest


def authorize_pilot_shard(arm: PilotArm, verified_bytes: bytes, grant: bytes) -> str:
    digest = _digest(verified_bytes)
    request = Request(
        Source(
            f"reason-c12-original-synthetic-train-{arm.value}",
            PILOT_VERSION,
            digest,
            SourceClass.INSTRUCTION,
        ),
        Purpose.SFT,
        ("serialize original authored synthetic work",),
    )
    authorize_training_bytes(request, verified_bytes, grant)
    return digest
