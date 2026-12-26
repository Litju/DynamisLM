"""Build and read the exact archive that a worker receives."""

from __future__ import annotations

import io
import tarfile
from collections.abc import Mapping
from pathlib import Path

from projects.harness.charter import ROOT, imports
from projects.harness.ledger import canonical
from projects.harness.runtime import pack


def members(raw: bytes) -> dict[str, bytes]:
    out = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        for member in archive:
            stream = archive.extractfile(member)
            if stream is not None:
                out[member.name] = stream.read()
    return out


def build(
    module: str, request: Mapping[str, object], files: Mapping[str, bytes], root: Path = ROOT
) -> bytes:
    """Pack a worker, everything it imports from this repository, its request and its inputs."""
    sources = {}
    for name in imports(module, root):
        # The worker imports ``dynamislm`` directly, without an installed wheel.
        sources[name.removeprefix("src/")] = (root / name).read_bytes()
    clash = set(sources) & set(files) | {"dispatch.json"} & set(files)
    if clash:
        raise ValueError(f"inputs may not replace worker files: {sorted(clash)}")
    return pack({**sources, **files, "dispatch.json": canonical(dict(request))})
