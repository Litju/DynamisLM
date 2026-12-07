"""Materialize paired V4 action-supervision files without loading model weights."""

from __future__ import annotations

import argparse
import copy
import json
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from projects.action.contracts import a02_v3_contract as v3
from projects.action.inference.a03_model_core import MAX_NEW
from projects.action.inference.a03_model_runtime import MAX_PROMPT
from projects.action.inference.a03_token_decoder import Grammar
from projects.action.operations import res833_operation_projection as projection
from projects.action.operations.a02_v3_preflight import TOKENIZER_DIR, load_pinned_tokenizer
from projects.action.training import res833_a2_dataset as dataset

PILOT_SEED = 833
FULL_SEED = 8332026
FULL_COUNTS = {"TRAIN": 6000, "DEV": 600, "DEV-OOD": 300}
PILOT_COUNTS = {"TRAIN": 192, "DEV": 144, "DEV-OOD": 144}
PREREGISTRATION = "docs/research/A2-PREREGISTRATION.md"
QUALIFICATION = v3.ROOT / "projects/action/experiments/a2/pilot-qualification-v4.json"
FROZEN_SOURCES = (
    PREREGISTRATION,
    "experiments/a02/submit-scientific-action-tool-v3.json",
    "experiments/a02/system-action-development-v3.txt",
    "formal/BindingCheck.lean",
    "formal/DynamisLM.lean",
    "formal/DynamisLM/ObservationBinding.lean",
    "formal/DynamisLM/OperationProjection.lean",
    "formal/OperationCheck.lean",
    "formal/lakefile.toml",
    "formal/lean-toolchain",
    "formal/res833_operation_conformance.py",
    "scripts/a02_v3_contract.py",
    "scripts/a03_scientific_admission.py",
    "scripts/a03_token_decoder.py",
    "scripts/research_ask.py",
    "scripts/research_scenarios.py",
    "scripts/res833_a2_audit.py",
    "scripts/res833_a2_build.py",
    "scripts/res833_a2_dataset.py",
    "scripts/res833_a2_overlap.py",
    "scripts/res833_a2_scenarios.py",
    "scripts/res833_operation_projection.py",
    "uv.lock",
)
PILOT_CHECKS = frozenset({"scientific", "renderer", "formal", "splits", "paired_shortcuts"})


def source_digests() -> dict[str, str]:
    raise ValueError(
        "The relocated code is not the historical A2 source closure; "
        "reproduce from pinned commit 4e6eb74e2a47e1fce867bfba9725768c37704212"
    )


def require_pilot_qualification() -> None:
    if not QUALIFICATION.is_file():
        raise ValueError("full generation requires a passing pilot receipt")
    receipt = v3.json_object(QUALIFICATION.read_text(encoding="utf-8"))
    checks = receipt.get("checks")
    if (
        receipt.get("schema") != "RES833_A2_PILOT_QUALIFICATION_V4"
        or receipt.get("disposition") != "PASS"
        or receipt.get("sources") != source_digests()
        or receipt.get("unresolved") != []
        or not isinstance(checks, dict)
        or checks.keys() != PILOT_CHECKS
        or any(value is not True for value in checks.values())
    ):
        raise ValueError("full generation requires a passing pilot on these sources")


def jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(v3.canonical(record) + "\n")


def minimal_tool() -> dict[str, Any]:
    tool = v3.tool_schema()
    params = tool["parameters"]
    del params["properties"]["operation"]
    params["required"].remove("operation")
    return tool


def minimal_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    result = copy.deepcopy(messages)
    lines = result[0]["content"].splitlines()
    if sum(line.startswith("operation:") for line in lines) != 1:
        raise ValueError("deployed instruction must contain exactly one operation field")
    result[0]["content"] = "\n".join(line for line in lines if not line.startswith("operation:"))
    return result


def paired_records(
    row: dict[str, Any], tokenizer: Any, s_min_tool: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, int]]:
    request = row["request"]
    hist = v3.build_action_prompt(tokenizer, request)
    messages = hist["messages"]
    historical = row["target_text"]
    visible_ids = v3.observation_ids(request)
    intent = row["intent_record"]
    refs = [f"observation-{position}" for position in intent["observation_indices"]]
    analysis = intent["analysis_class"]
    independent = v3.normalize_action(
        v3.validate_arguments(
            {
                "analysis_class": analysis,
                "operation": v3.operation_for(analysis, len(refs)),
                "observation_ids": refs,
                "target_claims": intent["requested_claims"],
            },
            visible_ids,
        )
    )
    if (
        row["visible_request"] != v3.visible_request(request)
        or row["messages"] != messages
        or v3.parse_action(historical, visible_ids) != independent
        or row["gold_action"] != independent
        or request["requested_claims"] != {"measurement": [], "relationship": []}
    ):
        raise ValueError(f"deployed renderer or target differs: {row['example_id']}")
    projected = row["s_min_projection"]
    if not Grammar(request).accepts(historical.encode()):
        raise ValueError(f"S-hist target is outside deployed grammar: {row['example_id']}")
    if projection.expand_s_min(projected, visible_ids) != row["gold_action"]:
        raise ValueError(f"S-min reconstruction differs: {row['example_id']}")
    min_payload = json.dumps({"name": v3.TOOL_NAME, "arguments": projected}, separators=(",", ":"))
    minimal = f"{v3.OPEN}{min_payload}{v3.CLOSE}"
    min_messages = minimal_messages(messages)
    min_prompt = tokenizer.apply_chat_template(
        min_messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
        strftime_now=v3.ACTION_TEMPLATE_DATE.strftime,
        xml_tools=[s_min_tool],
    )
    hist_ids = hist["prompt_token_ids"]
    min_ids = tokenizer.encode(min_prompt, add_special_tokens=False)
    tokens = {}
    for name, prompt, prefix, target in (
        ("hist", hist["rendered_prompt"], hist_ids, historical),
        ("min", min_prompt, min_ids, minimal),
    ):
        joint = tokenizer.encode(prompt + target, add_special_tokens=False)
        tail = len(joint) - len(prefix) + 1
        if joint[: len(prefix)] != prefix or not (0 < tail <= MAX_NEW):
            raise ValueError(f"invalid {name} target token boundary: {row['example_id']}")
        if not 0 < len(prefix) <= MAX_PROMPT:
            raise ValueError(f"{name} prompt exceeds deployed budget: {row['example_id']}")
        tokens[f"{name}_prompt"] = len(prefix)
        tokens[f"{name}_target_with_eos"] = tail
    return (
        {"id": row["example_id"], "messages": [*messages, _assistant(historical)]},
        {"id": row["example_id"], "messages": [*min_messages, _assistant(minimal)]},
        tokens,
    )


def _assistant(text: str) -> dict[str, str]:
    return {"role": "assistant", "content": text}


def build(destination: Path, counts: dict[str, int], stage: str) -> dict[str, Any]:
    if stage == "full":
        require_pilot_qualification()
    sources = source_digests()
    seed = FULL_SEED if stage == "full" else PILOT_SEED
    if destination.exists():
        raise FileExistsError(destination)
    tokenizer = load_pinned_tokenizer(TOKENIZER_DIR)
    s_min_tool = minimal_tool()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".res833-", dir=destination.parent) as workspace:
        output = Path(workspace) / "corpus"
        output.mkdir()
        files = {}
        for split, count in counts.items():
            rows = dataset.generate(split, seed, count)
            if len(rows) != count or len({row["example_id"] for row in rows}) != count:
                raise ValueError(f"wrong row count or duplicate examples in {split}")
            hist, minimal, audit = [], [], []
            for row in rows:
                hist_row, min_row, tokens = paired_records(row, tokenizer, s_min_tool)
                hist.append(hist_row)
                minimal.append(min_row)
                audit.append({**row, "token_counts": tokens})
            for variant, records in (("s-hist", hist), ("s-min", minimal), ("audit", audit)):
                filename = f"{split.lower()}.{variant}.jsonl"
                path = output / filename
                jsonl(path, records)
                blob = path.read_bytes()
                files[filename] = {"sha256": v3.sha256(blob), "bytes": len(blob), "rows": len(rows)}
        if source_digests() != sources:
            raise ValueError("A2 build sources changed during generation")
        manifest = {
            "schema": "RES833_A2_CORPUS_MANIFEST_V4",
            "stage": stage,
            "seed": seed,
            "files": files,
            "sources": sources,
            "tokenizer": v3.load_profile()["tokenizer"],
            "s_min_tool": s_min_tool,
        }
        (output / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        output.rename(destination)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "full"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    counts = FULL_COUNTS if args.stage == "full" else PILOT_COUNTS
    manifest = build(args.output, counts, args.stage)
    print(v3.canonical(manifest))


if __name__ == "__main__":
    main()
