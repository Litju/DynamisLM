"""Build a source-bound research CLI wheel from the exact committed Git head."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DOC = "projects/action/docs/RESEARCH-ASK.md"
CONFIG = "packaging/research-cli.toml"
PATHS = (
    "src/dynamislm",
    "scripts/__init__.py",
    "scripts/a02_v3_contract.py",
    "projects/__init__.py",
    "projects/action/__init__.py",
    "projects/action/contracts/__init__.py",
    "projects/action/evaluation/__init__.py",
    "projects/action/inference/__init__.py",
    "projects/action/operations/__init__.py",
    "projects/action/training/__init__.py",
    "projects/action/inference/research_cli.py",
    "scripts/research_ask.py",
    "scripts/research_scenarios.py",
    "projects/action/inference/alpha_adapter_bundle.py",
    "projects/action/inference/a02_dev_runtime.py",
    "projects/action/contracts/a02_v3_contract.py",
    "projects/action/evaluation/a02_v3_precision.py",
    "projects/action/inference/a03_model_core.py",
    "projects/action/inference/a03_model_runtime.py",
    "projects/action/inference/a03_hf_token_mask.py",
    "scripts/a03_scientific_admission.py",
    "projects/action/inference/a03_token_decoder.py",
    "projects/action/experiments/a0/requirements-colab.txt",
    "projects/action/experiments/a0/a02/development-profile-v3.json",
    "projects/action/experiments/a0/a02/model-comparison-protocol-v3.json",
    "projects/action/experiments/a0/a02/submit-scientific-action-tool-v3.json",
    "projects/action/experiments/a0/a02/system-action-development-v3.txt",
    "projects/action/experiments/a0/a02/tokenizer-files-v1.json",
    "LICENSE",
    "NOTICE.md",
    DOC,
    CONFIG,
)


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def canonical(data: object) -> bytes:
    return (json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n").encode()


def build(out: Path) -> None:
    commit = git("rev-parse", "HEAD").decode().strip()
    tree = git("rev-parse", f"{commit}^{{tree}}").decode().strip()
    epoch = git("show", "-s", "--format=%ct", commit).decode().strip()
    archive = git("archive", "--format=tar", commit, *PATHS)
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="dynamislm-cli-build-") as temporary:
        source = Path(temporary)
        with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
            bundle.extractall(source, filter="data")
        (source / CONFIG).rename(source / "pyproject.toml")
        (source / DOC).rename(source / "RESEARCH-CLI.md")
        files = {
            str(path.relative_to(source)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(source.rglob("*"))
            if path.is_file()
        }
        identity = {
            "source_commit": commit,
            "source_tree": tree,
            "source_selection_archive_sha256": hashlib.sha256(archive).hexdigest(),
            "artifact_content_sha256": hashlib.sha256(canonical(files)).hexdigest(),
            "included_source_file_sha256": files,
            "mode": "SYNTHETIC_RESEARCH_CLI",
        }
        (source / "projects/action/inference/_research_identity.json").write_bytes(
            canonical(identity)
        )
        subprocess.run(
            ["uv", "build", "--wheel", "--out-dir", str(out)],
            cwd=source,
            env={**os.environ, "SOURCE_DATE_EPOCH": epoch},
            check=True,
        )
    (wheel,) = out.glob("*.whl")
    (out / "build-receipt.json").write_bytes(
        canonical(
            {
                "source_commit": commit,
                "artifact_content_sha256": identity["artifact_content_sha256"],
                "wheel": wheel.name,
                "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
            }
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new output directory")
    args = parser.parse_args()
    build(args.out.resolve())


if __name__ == "__main__":
    main()
