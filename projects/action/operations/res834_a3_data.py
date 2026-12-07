"""Read the sealed A2 corpus and render the two A3 action schemas."""

from __future__ import annotations

import json
import tarfile
from functools import cache, partial
from pathlib import Path
from typing import Any

from projects.action.contracts import a02_v3_contract as v3
from projects.action.inference.a03_hf_token_mask import hf_prefix_mask
from projects.action.inference.a03_model_core import EOS, MAX_NEW, digest
from projects.action.inference.a03_model_runtime import MAX_PROMPT
from projects.action.inference.a03_token_decoder import Grammar, TokenMask
from projects.action.operations import res833_a2_build as a2
from projects.action.operations.res833_operation_projection import expand_s_min
from projects.action.training.a02_v3_training import TokenExample

MANIFEST = v3.ROOT / "projects/action/experiments/a2/full-manifest-v4.json"
STORAGE = v3.ROOT / "projects/action/experiments/a2/storage-v4.json"
SPLITS = {"train": 5799, "dev": 581, "dev-ood": 291}
SCHEMAS = ("s-hist", "s-min")


def frozen_manifest() -> dict[str, Any]:
    manifest = v3.json_object(MANIFEST.read_text())
    if (
        digest(MANIFEST) != v3.json_object(STORAGE.read_text())["retained_manifest_sha256"]
        or manifest["stage"] != "full-curated"
        or set(manifest["files"])
        != {f"{split}.{variant}.jsonl" for split in SPLITS for variant in (*SCHEMAS, "audit")}
        or manifest["s_min_tool"] != a2.minimal_tool()
    ):
        raise ValueError("A2 manifest differs")
    return manifest


def read_member(root: Path, split: str, variant: str) -> list[dict[str, Any]]:
    if split not in SPLITS or variant not in (*SCHEMAS, "audit"):
        raise ValueError("unknown frozen corpus member")
    manifest = frozen_manifest()
    if (root / "manifest.json").read_bytes() != MANIFEST.read_bytes():
        raise ValueError("local manifest differs from merged A2")
    filename = f"{split}.{variant}.jsonl"
    blob = (root / filename).read_bytes()
    binding = manifest["files"][filename]
    lines = blob.splitlines()
    if (
        len(lines) != SPLITS[split]
        or len(lines) != binding["rows"]
        or len(blob) != binding["bytes"]
        or v3.sha256(blob) != binding["sha256"]
    ):
        raise ValueError(f"frozen member differs: {filename}")
    return [v3.json_object(line.decode()) for line in lines]


def verify_copies(root: Path, archive: Path, drive: Path) -> dict[str, Any]:
    manifest = frozen_manifest()
    receipt = v3.json_object(STORAGE.read_text())
    for path in (archive, drive):
        if digest(path) != receipt["archive_sha256"] or path.stat().st_size != receipt["bytes"]:
            raise ValueError("A2 archive digest or size differs")
    expected = set(manifest["files"]) | {"manifest.json", "exclusion-ledger.json"}
    with tarfile.open(drive, "r:gz") as handle:
        members = handle.getmembers()
        files = [member for member in members if member.isfile()]
        if (
            len(files) != len(expected)
            or {m.name.removeprefix("./") for m in files} != expected
            or any(not (m.isfile() or (m.isdir() and m.name == ".")) for m in members)
        ):
            raise ValueError("A2 archive member inventory differs")
        for member in files:
            name = member.name.removeprefix("./")
            stream = handle.extractfile(member)
            if stream is None:
                raise ValueError(f"missing archived member: {name}")
            blob = stream.read()
            expected_hash = (
                manifest["files"][name]["sha256"]
                if name in manifest["files"]
                else manifest["exclusion_ledger"]["sha256"]
                if name == "exclusion-ledger.json"
                else receipt["retained_manifest_sha256"]
            )
            if blob != (root / name).read_bytes() or v3.sha256(blob) != expected_hash:
                raise ValueError(f"E: and Drive member differs: {name}")
    for split in SPLITS:
        for variant in (*SCHEMAS, "audit"):
            read_member(root, split, variant)
    return {
        "archive_sha256": receipt["archive_sha256"],
        "manifest_sha256": digest(MANIFEST),
        "matched_members": len(expected),
        "rows": SPLITS,
    }


class MinimalGrammar(Grammar):
    """V3 token grammar with the operation segment omitted."""

    def __init__(self, ids: list[str]):
        self.ids = ids
        self.edges = [{}]
        end = self._literal("}}}" + v3.CLOSE, 0)
        end = self._list(v3.RELATIONSHIP_LEVELS, end)
        end = self._literal(',"relationship":[', end)
        end = self._list(v3.MEASUREMENT_LEVELS, end)
        end = self._literal(',"target_claims":{"measurement":[', end)
        end = self._list(ids, end)
        end = self._literal(',"observation_ids":[', end)
        end = self._options((*v3.ANALYSIS_CLASSES, v3.NONE), end)
        self.start = frozenset(
            [
                self._literal(
                    f'{v3.OPEN}{{"name":{json.dumps(v3.TOOL_NAME)},"arguments":{{"analysis_class":',
                    end,
                )
            ]
        )


@cache
def grammar(schema: str, count: int) -> Grammar:
    request: dict[str, Any] = {"observations": [{} for _ in range(count)]}
    if schema == "s-hist":
        return Grammar(request)
    if schema == "s-min":
        return MinimalGrammar(v3.observation_ids(request))
    raise ValueError("unknown A3 schema")


def constrained_callback(mask: TokenMask, schema: str, count: int, prefix: list[int]) -> Any:
    return partial(hf_prefix_mask, mask, grammar(schema, count), prefix)


def syntax(schema: str, raw: str, ids: list[str]) -> dict[str, Any]:
    if schema == "s-hist":
        return v3.parse_action(raw, ids)
    if schema != "s-min":
        raise ValueError("unknown A3 schema")
    if (
        len(raw.encode()) > v3.MAX_ACTION_BYTES
        or not raw.startswith(v3.OPEN)
        or not raw.endswith(v3.CLOSE)
    ):
        raise ValueError("invalid action framing")
    envelope = v3.json_object(raw[len(v3.OPEN) : -len(v3.CLOSE)])
    if set(envelope) != {"name", "arguments"} or envelope["name"] != v3.TOOL_NAME:
        raise ValueError("invalid minimal action envelope")
    args = envelope["arguments"]
    expected = set(v3.ACTION_FIELDS) - {"operation"}
    if not isinstance(args, dict) or set(args) != expected:
        raise ValueError("minimal action fields differ")
    v3.validate_arguments({**args, "operation": v3.NONE}, ids)
    return args


def parse(schema: str, raw: str, ids: list[str]) -> dict[str, Any]:
    args = syntax(schema, raw, ids)
    return expand_s_min(args, ids) if schema == "s-min" else v3.normalize_action(args)


def render(tokenizer: Any, messages: list[dict[str, str]], tool: dict[str, Any]) -> str:
    rendered: str = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
        strftime_now=v3.ACTION_TEMPLATE_DATE.strftime,
        xml_tools=[tool],
    )
    return rendered


def examples(
    root: Path,
    tokenizer: Any,
    schema: str,
    split: str = "train",
    *,
    take: int | None = None,
) -> tuple[list[TokenExample], list[dict[str, Any]]]:
    if schema not in SCHEMAS or tokenizer.eos_token_id != EOS:
        raise ValueError("training schema or pinned EOS differs")
    targets = read_member(root, split, schema)
    rows = read_member(root, split, "audit")
    if take is not None:
        if not 0 < take <= len(rows):
            raise ValueError("qualification sample is outside the split")
        targets, rows = targets[:take], rows[:take]
    tool = v3.tool_schema() if schema == "s-hist" else frozen_manifest()["s_min_tool"]
    result = []
    seen = set()
    for row, item in zip(rows, targets, strict=True):
        key = item["id"]
        messages = item["messages"]
        base = v3.build_action_messages(row["request"])
        expected = base if schema == "s-hist" else a2.minimal_messages(base)
        ids = v3.observation_ids(row["request"])
        if (
            row["split"].lower() != split
            or key != row["example_id"]
            or key in seen
            or len(messages) != 3
            or messages[:2] != expected
            or messages[2]["role"] != "assistant"
        ):
            raise ValueError(f"training row identity or rendering differs: {key}")
        target = messages[2]["content"]
        if (
            not grammar(schema, len(ids)).accepts(target.encode())
            or parse(schema, target, ids) != row["gold_action"]
        ):
            raise ValueError(f"training target disagrees with V4 gold: {key}")
        prefix_text = render(tokenizer, expected, tool)
        prefix = list(tokenizer.encode(prefix_text, add_special_tokens=False))
        joint = list(tokenizer.encode(prefix_text + target, add_special_tokens=False))
        tail = joint[len(prefix) :]
        key_schema = "hist" if schema == "s-hist" else "min"
        if (
            joint[: len(prefix)] != prefix
            or EOS in tail
            or not tail
            or not 0 < len(prefix) <= MAX_PROMPT
            or len(tail) + 1 > MAX_NEW
            or row["token_counts"][f"{key_schema}_prompt"] != len(prefix)
            or row["token_counts"][f"{key_schema}_target_with_eos"] != len(tail) + 1
        ):
            raise ValueError(f"token boundary, count or EOS differs: {key}")
        result.append(TokenExample([*joint, EOS], len(prefix), key))
        seen.add(key)
    return result, rows
