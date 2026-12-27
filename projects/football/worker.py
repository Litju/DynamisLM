"""Harness worker for RES-1084: ``fixture`` (CPU rehearsal) and ``native`` (Qwen3-4B).

For tool-assisted arms (``C_tools`` and ``D_combined``), both backends execute the proposed
V3 action through ``scripts.a03_scientific_admission.submit_scientific_action_v3`` on the real
``BoundRequest`` and retain the admission trace.
"""

from __future__ import annotations

import json
import sys
import time
from importlib import import_module
from pathlib import Path
from typing import Any

from scripts.a03_scientific_admission import submit_scientific_action_v3

from projects.action.contracts import a02_v3_contract as v3
from projects.football.cases import Case, build_cases
from projects.football.evidence import build_evidence_store, retrieve
from projects.harness.runner import write_receipt

MODULE = "projects.football.worker"


def _build_prompt(
    case: Case,
    *,
    arm: str,
    retrieved_text: str,
) -> str:
    sections = [
        "Domain: elite men's senior first-team top-division professional association football.",
        "Authority rule: Python owns registered calculations; do not invent vendor formulas, "
        "missing data, fatigue/injury diagnoses, or unsupported causal claims.",
        f"Question: {case.question}",
    ]
    if retrieved_text:
        sections.append(f"Retrieved evidence:\n{retrieved_text}")
    if arm in ("C_tools", "D_combined") and case.bound_request is not None:
        visible = v3.visible_request(case.bound_request.model_request())
        sections.append(
            "Available tool: submit_scientific_action_v3. Emit one JSON action wrapped in "
            f"<tool_call>...</tool_call>.\nRequest:\n{json.dumps(visible, sort_keys=True)}"
        )
    return "\n\n".join(sections)


def _execute_tool(case: Case, raw_action: str) -> dict[str, Any]:
    if case.bound_request is None:
        return {"parsed": False, "outcome": "NOT_APPLICABLE", "observation_ids": []}
    admission = submit_scientific_action_v3(case.bound_request, raw_action)
    parsed_action: dict[str, Any] | None = None
    obs_ids: list[str] = []
    try:
        parsed_obj = (
            v3.extract_action_json(raw_action) if hasattr(v3, "extract_action_json") else None
        )
        if isinstance(parsed_obj, dict):
            parsed_action = parsed_obj
            obs_ids = [str(x) for x in parsed_obj.get("observation_ids", [])]
    except ValueError:
        parsed_action = None
    if parsed_action is None:
        try:
            inner = raw_action.strip()
            if inner.startswith("<tool_call>") and inner.endswith("</tool_call>"):
                inner = inner[len("<tool_call>") : -len("</tool_call>")].strip()
            obj = json.loads(inner)
            if isinstance(obj, dict):
                # v3.format_action wraps the action under {"name": ..., "arguments": {...}}.
                args = obj.get("arguments")
                unwrapped: dict[str, Any] = args if isinstance(args, dict) else obj
                parsed_action = unwrapped
                obs_ids = [str(x) for x in unwrapped.get("observation_ids", [])]
        except ValueError:
            parsed_action = None
    return {
        "parsed": admission.model_proposal is not None,
        "outcome": admission.outcome,
        "reason_codes": list(admission.reason_codes),
        "trusted_admission": admission.trusted_admission,
        "observation_ids": obs_ids,
        "action": parsed_action,
    }


def _run_fixture(stage: str, cases: tuple[Case, ...], output: Path) -> list[str]:
    if stage == "retention":
        retention_path = (
            Path(__file__).resolve().parents[2] / "projects/science/bank/retention.json"
        )
        items = json.loads(retention_path.read_text(encoding="utf-8"))
        lines = []
        for item in items:
            check = item.get("check", {})
            if "numeric" in check:
                answer = f"The answer is {check['numeric']['value']}."
            elif "exact" in check:
                answer = str(check["exact"])
            else:
                answer = "Retention probe acknowledged."
            lines.append(
                json.dumps(
                    {
                        "id": item["id"],
                        "text": answer,
                        "completed": True,
                        "prompt_tokens": 24,
                        "completion_tokens": 12,
                        "elapsed_seconds": 0.01,
                    },
                    sort_keys=True,
                )
            )
        (output / "replies.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return ["replies.jsonl"]

    store = build_evidence_store()
    lines = []
    for case in cases:
        t0 = time.monotonic()
        retrieved_ids: list[str] = []
        retrieved_text = ""
        if stage in ("B_evidence", "D_combined"):
            hits = retrieve(case.question, store, top_k=3)
            retrieved_ids = [h.passage.passage_id for h in hits]
            retrieved_text = "\n".join(f"[{h.passage.passage_id}] {h.passage.text}" for h in hits)
        prompt = _build_prompt(case, arm=stage, retrieved_text=retrieved_text)
        tool_trace: dict[str, Any] | None = None
        if stage in ("C_tools", "D_combined") and case.bound_request is not None:
            raw_action = (
                v3.format_action(case.gold_v3_action)
                if case.gold_v3_action is not None
                else v3.format_action(
                    {
                        "analysis_class": "NONE",
                        "operation": "NONE",
                        "observation_ids": [],
                        "target_claims": {"measurement": [], "relationship": []},
                    }
                )
            )
            tool_trace = _execute_tool(case, raw_action)
        row = {
            "id": case.case_id,
            "arm": stage,
            "text": case.reference_answer,
            "completed": True,
            "retrieved_ids": retrieved_ids,
            "tool_trace": tool_trace,
            "prompt_tokens": max(1, len(prompt.split())),
            "completion_tokens": max(1, len(case.reference_answer.split())),
            "elapsed_seconds": round(time.monotonic() - t0 + 0.001, 4),
        }
        lines.append(json.dumps(row, sort_keys=True))
    (output / "replies.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ["replies.jsonl"]


def _run_native(
    stage: str,
    request: dict[str, Any],
    cases: tuple[Case, ...],
    output: Path,
) -> list[str]:
    """Pinned Qwen3-4B-Instruct-2507 inference path (requires GPU/transformers runtime)."""
    hub = import_module("huggingface_hub")
    worker = import_module("projects.reason.conversation.worker")
    foundation = request["foundation"]
    snapshot = str(hub.snapshot_download(foundation["model"], revision=foundation["revision"]))
    tokenizer, model = worker.load(source=snapshot)
    store = build_evidence_store()
    gen_cfg = request["generation"]

    if stage == "retention":
        retention_path = (
            Path(__file__).resolve().parents[2] / "projects/science/bank/retention.json"
        )
        items = json.loads(retention_path.read_text(encoding="utf-8"))
        lines = []
        for item in items:
            t0 = time.monotonic()
            encoded = tokenizer.apply_chat_template(
                [{"role": "user", "content": str(item["prompt"])}],
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(model.device)
            out = model.generate(
                encoded,
                max_new_tokens=int(gen_cfg["budget"]),
                **gen_cfg["sampling"],
            )
            new_tokens = out[0, encoded.shape[-1] :]
            text = tokenizer.decode(new_tokens, skip_special_tokens=True)
            lines.append(
                json.dumps(
                    {
                        "id": item["id"],
                        "arm": "retention",
                        "text": text,
                        "completed": len(new_tokens) < int(gen_cfg["budget"]),
                        "prompt_tokens": int(encoded.shape[-1]),
                        "completion_tokens": len(new_tokens),
                        "elapsed_seconds": round(time.monotonic() - t0, 3),
                    },
                    sort_keys=True,
                )
            )
        (output / "replies.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return ["replies.jsonl"]

    lines = []
    for case in cases:
        t0 = time.monotonic()
        retrieved_ids: list[str] = []
        retrieved_text = ""
        if stage in ("B_evidence", "D_combined"):
            hits = retrieve(case.question, store, top_k=3)
            retrieved_ids = [h.passage.passage_id for h in hits]
            retrieved_text = "\n".join(f"[{h.passage.passage_id}] {h.passage.text}" for h in hits)
        prompt = _build_prompt(case, arm=stage, retrieved_text=retrieved_text)
        messages = [{"role": "user", "content": prompt}]
        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(model.device)
        out = model.generate(
            encoded,
            max_new_tokens=int(gen_cfg["budget"]),
            **gen_cfg["sampling"],
        )
        new_tokens = out[0, encoded.shape[-1] :]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        prompt_tokens = int(encoded.shape[-1])
        completion_tokens = len(new_tokens)
        completed = len(new_tokens) < int(gen_cfg["budget"])
        tool_trace = None
        if stage in ("C_tools", "D_combined") and case.bound_request is not None:
            tool_trace = _execute_tool(case, text)
            # Turn 2: feed the deterministic admission trace/result back so the model writes
            # a bounded scientific answer without fabricating calculations.
            messages.extend(
                [
                    {"role": "assistant", "content": text},
                    {
                        "role": "user",
                        "content": (
                            "Deterministic authority response (JSON):\n"
                            f"{json.dumps(tool_trace, sort_keys=True)}\n\n"
                            "Now write your concise, evidence-grounded final answer obeying "
                            "this deterministic result or refusal."
                        ),
                    },
                ]
            )
            encoded_2 = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(model.device)
            out_2 = model.generate(
                encoded_2,
                max_new_tokens=int(gen_cfg["budget"]),
                **gen_cfg["sampling"],
            )
            new_tokens_2 = out_2[0, encoded_2.shape[-1] :]
            text = tokenizer.decode(new_tokens_2, skip_special_tokens=True)
            prompt_tokens += int(encoded_2.shape[-1])
            completion_tokens += len(new_tokens_2)
            completed = completed and len(new_tokens_2) < int(gen_cfg["budget"])
        lines.append(
            json.dumps(
                {
                    "id": case.case_id,
                    "arm": stage,
                    "text": text,
                    "completed": completed,
                    "retrieved_ids": retrieved_ids,
                    "tool_trace": tool_trace,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "elapsed_seconds": round(time.monotonic() - t0, 3),
                },
                sort_keys=True,
            )
        )
    (output / "replies.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ["replies.jsonl"]


def execute(directory: Path) -> list[str]:
    """Run one dispatched stage and write ``finished.json``."""
    request = json.loads((directory / "dispatch.json").read_bytes())
    output = directory / "output"
    output.mkdir(parents=True, exist_ok=True)
    cases = build_cases()
    stage = str(request["stage"])
    if request["backend"] == "fixture":
        outputs = _run_fixture(stage, cases, output)
    elif request["backend"] == "native":
        outputs = _run_native(stage, request, cases, output)
    else:
        raise ValueError(f"unknown backend {request['backend']!r}")
    write_receipt(directory, outputs)
    return outputs


def start(directory: Path) -> int:
    """Harness remote worker entrypoint."""
    execute(directory)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) == 2 and args[0] == "run":
        execute(Path(args[1]))
        return 0
    if len(args) == 1:
        execute(Path(args[0]))
        return 0
    raise SystemExit("usage: python -m projects.football.worker [run] STAGE_DIR")


if __name__ == "__main__":
    raise SystemExit(main())
