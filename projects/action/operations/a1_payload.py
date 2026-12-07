"""Build the gold-free A1 inference payload (RES-832).

The scientific contract stays local: the 48 authored cases, the frozen gold, the adjudication
strata and the retrospective gold never leave this machine. What is transported is the minimum a
remote T4 needs to execute the frozen calls:

* the exact model-visible request object for every planned generation;
* the exact rendered chat messages that produced the sealed prompt digest;
* the per-item request and prompt digests from the sealed call manifest;
* the inference modules, prompt/tool assets, pinned requirement files and the verified adapter
  archive;
* development-only smoke input (never part of the evaluation cohort).

D6 is included by exporting only its blinded requests, which is exactly what the retrospective
arm needs; its gold is read locally by the scorer and is not transported.

Every digest is recomputed here against the seal before anything is written, so a payload that
would run a different prompt fails closed at build time. The worker recomputes the same digests
again on the remote, so transport corruption fails closed there as well.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any

from projects.action.contracts import a02_v3_contract as v3
from projects.action.contracts import a1_manifest
from projects.action.operations import a1_cases, a1_work_order
from projects.action.operations import a1_representation as rep

ROOT = Path(__file__).resolve().parents[3]
WORK_ORDER_SCHEMA = a1_work_order.WORK_ORDER_SCHEMA
PAYLOAD_SCHEMA = "DYNAMISLM_A1_INFERENCE_PAYLOAD_V1"
SMOKE_SCHEMA = a1_work_order.SMOKE_SCHEMA
SMOKE_PATH = ROOT / "projects/action/experiments/a1/smoke-input-v1.json"
SMOKE_CONDITIONS = (
    {"label": "M0-native", "model": "M0", "decoder": "N"},
    {"label": "M0-constrained", "model": "M0", "decoder": "C1"},
    {"label": "M1-native", "model": "M1", "decoder": "N"},
    {"label": "M1-constrained", "model": "M1", "decoder": "C1"},
)
# Priority for execution: principal factorial first, then diagnostics, retrospective, probes.
ROLE_ORDER = (
    "PRINCIPAL_FACTORIAL",
    "DIAGNOSTIC",
    "DIAGNOSTIC_ASSISTED",
    "DIAGNOSTIC_FEWSHOT",
    "RETROSPECTIVE_NOT_FINAL_EVIDENCE",
    "SHORTCUT_PROBE",
)
# The payload source set: inference modules, prompt authority and pinned requirement files only.
# `a1_cases`, the case manifest, the seal and this builder are deliberately absent. The worker
# verifies the transported work order through `a1_work_order`, which cannot reach the authored
# cohort, the gold or the adjudication metadata.
SOURCE_PATHS = (
    "src/dynamislm",
    "scripts/__init__.py",
    "projects/__init__.py",
    "projects/action/__init__.py",
    "projects/action/contracts/__init__.py",
    "projects/action/contracts/a02_v3_contract.py",
    "projects/action/evaluation/__init__.py",
    "projects/action/inference/__init__.py",
    "projects/action/operations/__init__.py",
    "projects/action/training/__init__.py",
    "projects/action/inference/a02_remote.py",
    "scripts/a02_v3_contract.py",
    "projects/action/evaluation/a02_v3_precision.py",
    "projects/action/inference/a03_hf_token_mask.py",
    "projects/action/inference/a03_model_core.py",
    "projects/action/inference/a03_token_decoder.py",
    "projects/action/inference/a1_backend.py",
    "projects/action/operations/a1_chain.py",
    "projects/action/operations/a1_run.py",
    "projects/action/operations/a1_work_order.py",
    "projects/action/inference/alpha_adapter_bundle.py",
    "projects/action/experiments/a0/requirements-colab.txt",
    "projects/action/experiments/a0/a02/development-profile-v3.json",
    "projects/action/experiments/a0/a02/model-comparison-protocol-v3.json",
    "projects/action/experiments/a0/a02/submit-scientific-action-tool-v3.json",
    "projects/action/experiments/a0/a02/system-action-development-v3.txt",
    "projects/action/experiments/a0/a02/tokenizer-files-v1.json",
    "projects/action/experiments/a0/a02/training-requirements-v1.txt",
)
# Never transported, and asserted so at build time.
FORBIDDEN_SOURCE_PATHS = (
    "projects/action/evaluation/a1_analysis.py",
    "projects/action/operations/a1_author.py",
    "projects/action/evaluation/a1_baselines.py",
    "projects/action/operations/a1_cases.py",
    "projects/action/contracts/a1_manifest.py",
    "projects/action/operations/a1_payload.py",
    "projects/action/operations/a1_retrospective.py",
    "projects/action/evaluation/a1_score.py",
    "projects/action/operations/a1_shortcut.py",
    "projects/action/experiments/a1/call-manifest-v1.json",
    "projects/action/experiments/a1/cases-v1.json",
    "projects/action/operations/a1_v2.py",
    "projects/action/evaluation/a1_v2_score.py",
    "projects/action/operations/a1_v2_session.py",
    "projects/action/experiments/a1/call-manifest-v2.json",
    "projects/action/experiments/a1/analysis-plan-v2.json",
)
# Keys that would leak evaluation material into the transported payload.
FORBIDDEN_KEYS = a1_work_order.FORBIDDEN_KEYS


# One error type across the transport boundary: a remote fails closed on the same exception the
# local builder raises, without importing the builder.
PayloadError = a1_work_order.PayloadError


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _cases_by_id() -> dict[str, dict[str, Any]]:
    """Local-only case inventory. Never transported; supplies the request for each item."""
    from projects.action.contracts import a02_v3_decision as decision
    from projects.action.operations import a1_retrospective, a1_shortcut

    cases = {case["case_id"]: case for case in a1_cases.load_manifest()["cases"]}
    if a1_retrospective.available():
        cases.update({case["case_id"]: case for case in a1_retrospective.cohort_cases()})
    examples = a1_shortcut.probe_examples(decision.load_protocol())
    for variant in a1_shortcut.VARIANTS:
        for case in a1_shortcut.probe_cases(examples, variant):
            cases[case["case_id"]] = case
    return cases


def retrospective_available() -> bool:
    from projects.action.operations import a1_retrospective

    return a1_retrospective.available()


def _messages(
    item: dict[str, Any], condition: dict[str, Any]
) -> tuple[dict[str, Any], str, list[dict[str, str]]]:
    case = item["case"]
    request = rep.request_for(condition["representation"], case)
    messages = rep.render_messages(request, condition["system"], condition["fewshot"])
    request_digest = rep.request_sha256(request)
    prompt_digest = v3.sha256(v3.canonical(messages).encode())
    if request_digest != item["request_sha256"]:
        raise PayloadError(f"{condition['arm']}: request digest drift at {item['case_id']}")
    if prompt_digest != item["prompt_sha256"]:
        raise PayloadError(f"{condition['arm']}: prompt digest drift at {item['case_id']}")
    return request, request_digest, messages


def _forbidden(value: Any, path: str) -> None:
    a1_work_order.screen(value, path)


def condition_work(condition: dict[str, Any], cases: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """One payload condition: exact requests, exact messages, both frozen digests."""
    items = []
    for entry in condition["items"]:
        case = cases.get(entry["case_id"])
        if case is None:
            raise PayloadError(f"{condition['arm']}: unknown case {entry['case_id']}")
        request, request_digest, messages = _messages({**entry, "case": case}, condition)
        items.append(
            {
                "case_id": entry["case_id"],
                "cluster": entry["cluster"],
                "request": request,
                "request_sha256": request_digest,
                "prompt_sha256": entry["prompt_sha256"],
                "messages": messages,
            }
        )
    return {
        "arm": condition["arm"],
        "role": condition["role"],
        "model": condition["model"],
        "representation": condition["representation"],
        "decoder": condition["decoder"],
        "system": condition["system"],
        "fewshot": condition["fewshot"],
        "condition_sha256": condition["condition_sha256"],
        "items": items,
    }


def smoke_work() -> dict[str, Any]:
    """Development-only execution input, outside the frozen evaluation cohort."""
    value = v3.json_object(SMOKE_PATH.read_text(encoding="utf-8"))
    if value.get("schema") != SMOKE_SCHEMA:
        raise PayloadError("A1 smoke input schema differs")
    if value.get("purpose") != "DEVELOPMENT_ONLY_EXECUTION_CHECK":
        raise PayloadError("A1 smoke input is not marked development-only")
    if set(value) != {"schema", "purpose", "note", "request", "expectation"}:
        raise PayloadError("A1 smoke input fields differ")
    _forbidden(value, "smoke")
    request = value["request"]
    visible = v3.visible_request(request)
    if len(visible["observations"]) != 2:
        raise PayloadError("A1 smoke input needs exactly two observations")
    messages = rep.render_messages(request, "S-hist", "0")
    return {
        "schema": SMOKE_SCHEMA,
        "purpose": "DEVELOPMENT_ONLY_EXECUTION_CHECK",
        "expectation": value["expectation"],
        "request": request,
        "request_sha256": rep.request_sha256(request),
        "prompt_sha256": v3.sha256(v3.canonical(messages).encode()),
        "messages": messages,
        "conditions": list(SMOKE_CONDITIONS),
    }


def work_order(commit: str | None = None, *, require_retrospective: bool = True) -> dict[str, Any]:
    """The frozen work order, verified against the seal before it is returned.

    D6 can only be reconstructed where the private RES-774 evidence root exists. A production
    payload must carry it: the campaign accounts for all 1,332 generations, so a payload without
    the 192 retrospective calls is refused rather than silently shrunk. A machine without the
    evidence (hosted CI) can build the CI-verifiable subset explicitly, and the returned record
    states that the retrospective arm is absent.
    """
    sealed = a1_manifest.load_manifest()
    retrospective = sealed["retrospective"]
    # The seal records the D6 digest and the state of the machine that built it. The runtime
    # authority is whether the private cohort is readable *now*.
    present = retrospective_available()
    if require_retrospective and not present:
        raise PayloadError(
            "the sealed work order requires the private RES-774 retrospective cohort; "
            "build with require_retrospective=False only for CI-verifiable inspection"
        )
    cases = _cases_by_id()
    if present:
        conditions = [*sealed["conditions"], *retrospective["conditions"]]
        included = True
    else:
        # The seal always records the D6 conditions; without the private cohort their requests
        # cannot be reconstructed, so the CI-verifiable subset excludes them explicitly.
        conditions = list(sealed["conditions"])
        included = False
    work = [condition_work(condition, cases) for condition in conditions]
    work.sort(key=lambda entry: ROLE_ORDER.index(entry["role"]))
    for entry in work:
        _forbidden(entry, entry["arm"])
    planned = sum(len(entry["items"]) for entry in work)
    expected = sealed["total_planned_generations"] if included else sealed["planned_generations"]
    if planned != expected:
        raise PayloadError(f"work order generation count differs: {planned} != {expected}")
    if len(work) != (20 if included else 18):
        raise PayloadError(f"work order condition count differs: {len(work)}")
    principal = sum(len(entry["items"]) for entry in work if entry["role"] == "PRINCIPAL_FACTORIAL")
    if principal != 384:
        raise PayloadError(f"principal factorial count differs: {principal}")
    return {
        "schema": WORK_ORDER_SCHEMA,
        "source_commit": commit,
        "sealed_manifest_sha256": digest(a1_manifest.SEAL_PATH),
        "case_manifest_sha256": sealed["case_manifest_sha256"],
        "planned_conditions": len(work),
        "planned_generations": planned,
        "principal_generations": principal,
        "retrospective_included": included,
        "retrospective_digest": retrospective.get("digest"),
        "conditions": work,
        "smoke": smoke_work(),
        "priority": list(ROLE_ORDER),
    }


def verify_work_order(value: dict[str, Any]) -> dict[str, Any]:
    """Recompute every transported digest. Delegates to the transport-only module."""
    return a1_work_order.verify(value)


def _source_inventory(revision: str | None = None) -> tuple[dict[str, Any], bytes]:
    """Assert the upload source set cannot reach the authored cohort, gold or the seal."""
    if revision is None:
        revision = _git("rev-parse", "HEAD")
    if len(revision) != 40 or any(character not in "0123456789abcdef" for character in revision):
        raise PayloadError("payload source revision must be a full Git commit")
    kind = subprocess.run(
        ["git", "cat-file", "-t", revision], cwd=ROOT, capture_output=True, text=True, check=False
    )
    if kind.returncode or kind.stdout.strip() != "commit":
        raise PayloadError("payload source revision must be a full Git commit")
    overlap = sorted(
        allowed
        for allowed in SOURCE_PATHS
        if any(
            PurePosixPath(allowed) == PurePosixPath(forbidden)
            or PurePosixPath(allowed) in PurePosixPath(forbidden).parents
            for forbidden in FORBIDDEN_SOURCE_PATHS
        )
    )
    if overlap:
        raise PayloadError(f"payload source set contains evaluation material: {overlap}")
    missing = [path for path in SOURCE_PATHS if not (ROOT / path).exists()]
    if missing:
        raise PayloadError(f"payload source set is missing committed paths: {missing}")
    archived = (
        subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", "-z", revision, "--", *SOURCE_PATHS], cwd=ROOT
        )
        .decode()
        .split("\0")
    )
    tracked = [path for path in archived if path]
    untracked = [
        path
        for path in SOURCE_PATHS
        if not any(item == path or item.startswith(path + "/") for item in tracked)
    ]
    if untracked:
        raise PayloadError(f"payload source set is not in the committed tree: {untracked}")
    data = subprocess.check_output(
        ["git", "archive", "--format=tar", revision, "--", *SOURCE_PATHS], cwd=ROOT
    )
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        members = archive.getmembers()
        if any(not (member.isfile() or member.isdir()) for member in members):
            raise PayloadError("payload source archive contains a non-regular member")
        files = [member.name for member in members if member.isfile()]
        for member in members:
            if member.isfile():
                content = archive.extractfile(member)
                if content is None:
                    raise PayloadError(
                        f"payload source archive member is unreadable: {member.name}"
                    )
                committed = subprocess.check_output(
                    ["git", "show", f"{revision}:{member.name}"], cwd=ROOT
                )
                if content.read() != committed:
                    raise PayloadError(f"payload source archive bytes differ: {member.name}")
    if len(files) != len(set(files)) or set(files) != set(tracked):
        raise PayloadError("payload source Git tree and archive members differ")
    return {
        "paths": len(SOURCE_PATHS),
        "files": len(files),
        "forbidden_absent": list(FORBIDDEN_SOURCE_PATHS),
    }, data


def source_inventory(revision: str | None = None) -> dict[str, Any]:
    return _source_inventory(revision)[0]


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def build(
    directory: Path, order_builder: Any = None, runs: Path | None = None
) -> tuple[Path, dict[str, Any]]:
    """Assemble the upload: minimal source, verified work order, verified adapter bundle.

    ``order_builder`` and ``runs`` select the v2 work order and its own chain directory; v2 is a
    single session, so no smoke receipt from another design is ever carried into it.
    """
    if _git("status", "--porcelain", "--untracked-files=no"):
        raise PayloadError("A1 payload requires the exact clean committed source")
    head = _git("rev-parse", "HEAD")
    inventory, source_bytes = _source_inventory(head)
    directory.mkdir(parents=True, exist_ok=True)
    order = (order_builder or work_order)(head)
    source = directory / "source.tar"
    source.unlink(missing_ok=True)
    source.write_bytes(source_bytes)
    order_path = directory / "work-order.json"
    order_path.write_text(v3.canonical(order) + "\n", encoding="utf-8")
    bundle_source = Path(
        "/home/litju/.local/share/dynamislm-evidence/RES-772-adapter-bundle/first.tar"
    )
    if not bundle_source.is_file():
        raise PayloadError("the verified adapter bundle is unavailable")
    bundle = directory / "bundle.tar"
    shutil.copyfile(bundle_source, bundle)
    from projects.action.inference import alpha_adapter_bundle

    alpha_adapter_bundle.verified_payload(bundle)
    prior = sorted((runs or ROOT / "projects/action/experiments/a1/.runs").glob("*.jsonl"))
    # A continuation session must not re-run the four authorized smoke generations, so the smoke
    # receipt travels with the payload once the first session has produced it.
    smoke_receipt = ROOT / "projects/action/experiments/a1/.campaign/smoke-receipt.json"
    smoke = smoke_receipt if smoke_receipt.is_file() and order_builder is None else None
    payload = directory / "a1-payload.tar"
    payload.unlink(missing_ok=True)
    with tarfile.open(payload, "x") as archive:
        for path in (source, order_path, bundle):
            archive.add(path, arcname=path.name)
        if smoke is not None:
            archive.add(smoke, arcname="smoke-receipt.json")
        for path in prior:
            archive.add(path, arcname=f"runs/{path.name}")
    receipt = {
        "schema": PAYLOAD_SCHEMA,
        "source_commit": head,
        "source_tar_sha256": digest(source),
        "source_tar_bytes": source.stat().st_size,
        "source_inventory": inventory,
        "work_order_sha256": digest(order_path),
        "bundle_tar_sha256": digest(bundle),
        "payload_sha256": digest(payload),
        "payload_bytes": payload.stat().st_size,
        "planned_generations": order["planned_generations"],
        "planned_conditions": order["planned_conditions"],
        "principal_generations": order.get("principal_generations", 384),
        "smoke_conditions": len(order["smoke"]["conditions"]),
        "smoke_receipt_included": smoke is not None,
        "prior_evidence_arms": len(prior),
        "prior_evidence_lines": sum(
            len([line for line in path.read_bytes().split(b"\n") if line]) for path in prior
        ),
    }
    (directory / "payload-receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    )
    return payload, receipt
