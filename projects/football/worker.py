"""Harness worker for RES-1084: ``fixture`` (CPU rehearsal) and ``native`` (Qwen3-4B).

Single-stage design: one invocation loads ``Qwen/Qwen3-4B-Instruct-2507`` ONCE, executes all
four matched arms (``A_native``, ``B_evidence``, ``C_tools``, ``D_combined``) plus the 24
retention probes in batches, persists every JSONL file incrementally after each batch, and
respects the stage deadline.

Authority discipline:
- All four arms render the identical ``v3.visible_request(case.bound_request.model_request())``
  observations whenever ``case.bound_request is not None``, with neutral authority wording.
- Tool-assisted arms (``C_tools`` and ``D_combined``) include the exact V3 tool schema & enums
  from ``v3.build_tool_schema()``, execute Turn-1 output through
  ``scripts.a03_scientific_admission.submit_scientific_action_v3``, and pass ONLY the actual
  authorized result / claim authority / refusal / bound observation identities back to Turn 2.
- Raw Turn-1 output is retained as ``turn1_text``. ``case.reference_answer`` never enters any
  prompt or native tool payload.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from importlib import import_module
from pathlib import Path
from typing import Any

from scripts.a03_scientific_admission import Admission, submit_scientific_action_v3

from projects.action.contracts import a02_v3_contract as v3
from projects.football.cases import Case, build_cases
from projects.football.evidence import build_evidence_store, retrieve
from projects.harness.runner import write_receipt

MODULE = "projects.football.worker"
ARMS: tuple[str, ...] = ("A_native", "B_evidence", "C_tools", "D_combined")
OUTPUT_FILES: tuple[str, ...] = (
    "A_native.jsonl",
    "B_evidence.jsonl",
    "C_tools.jsonl",
    "D_combined.jsonl",
    "retention.jsonl",
)
_STARTED = "DYNAMISLM_STAGE_STARTED"
CLOSING_SECONDS = 240.0
_ROOT = Path(__file__).resolve().parents[2]
_RETENTION_JSON = _ROOT / "projects/science/bank/retention.json"

ModelLoader = Callable[[str, str], tuple[Any, Any]]


def _deadline(request: Mapping[str, Any]) -> float:
    """Monotonic deadline inside the worker, reserving ``CLOSING_SECONDS`` for teardown."""
    if "window" not in request:
        return math.inf
    elapsed = time.time() - float(os.environ.get(_STARTED, time.time()))
    return time.monotonic() - elapsed + float(request["window"]) - CLOSING_SECONDS


def _format_bound_observations(admission: Admission) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for obs in admission.observations:
        rows.append(
            {
                "observation_id": obs.observation_id.value,
                "observed_at": obs.context.observed_at.isoformat(),
                "metric": obs.identity.semantic.metric_definition.stable_id,
                "protocol": (
                    obs.identity.semantic.protocol.stable_id
                    if obs.identity.semantic.protocol is not None
                    else None
                ),
                "device": (
                    obs.identity.acquisition.device.stable_id
                    if obs.identity.acquisition.device is not None
                    else None
                ),
                "value": getattr(obs.result.value, "value", None),
                "unit": obs.result.unit.display_label if obs.result.unit is not None else None,
            }
        )
    return rows


def _format_result(admission: Admission) -> dict[str, Any] | None:
    res = admission.result
    if res is None:
        return None
    return {
        "operation": res.operation.stable_id,
        "canonical_support_hash": (
            res.support.canonical_support_hash if res.support is not None else None
        ),
        "estimates": [
            {
                "estimand": est.estimand.stable_id,
                "value": float(est.value),
                "unit": est.unit.display_label,
                "estimator": est.estimator.stable_id,
            }
            for est in res.estimates
        ],
    }


def _format_claim_authority(admission: Admission) -> dict[str, Any] | None:
    ca = admission.claim_authority
    if ca is None:
        return None
    return {
        "status": ca.status.value,
        "allowed_measurement_levels": [lvl.value for lvl in ca.allowed_measurement_levels],
        "allowed_relationship_levels": [lvl.value for lvl in ca.allowed_relationship_levels],
        "blocked_claims": list(ca.blocked_claims),
        "safe_descriptions": list(ca.safe_descriptions),
        "reason_codes": list(ca.reason_codes),
    }


def _execute_tool(case: Case, raw_action: str) -> dict[str, Any]:
    """Adjudicate Turn-1 output via ``submit_scientific_action_v3`` and serialize full trace."""
    if case.bound_request is None:
        return {
            "parsed": False,
            "outcome": "NOT_APPLICABLE",
            "trusted_admission": "NOT_REACHED",
            "execution_authorized": False,
            "operation_executed": False,
            "reason_codes": [],
            "observation_ids": [],
            "action": None,
            "result": None,
            "claim_authority": None,
            "bound_observations": [],
        }
    admission = submit_scientific_action_v3(case.bound_request, raw_action)
    parsed_action: dict[str, Any] | None = None
    obs_ids: list[str] = []
    try:
        inner = raw_action.strip()
        if inner.startswith("<tool_call>") and inner.endswith("</tool_call>"):
            inner = inner[len("<tool_call>") : -len("</tool_call>")].strip()
        else:
            start = inner.find("<tool_call>")
            end = inner.find("</tool_call>")
            if start != -1 and end > start:
                inner = inner[start + len("<tool_call>") : end].strip()
        obj = json.loads(inner)
        if isinstance(obj, dict):
            # v3.format_action wraps the action under {"name": ..., "arguments": {...}}.
            args = obj.get("arguments")
            unwrapped: dict[str, Any] = args if isinstance(args, dict) else obj
            parsed_action = unwrapped
            raw_ids = unwrapped.get("observation_ids", [])
            if isinstance(raw_ids, list):
                obs_ids = [str(x) for x in raw_ids]
    except ValueError:
        parsed_action = None

    return {
        "parsed": admission.model_proposal is not None,
        "outcome": admission.outcome,
        "trusted_admission": admission.trusted_admission,
        "execution_authorized": bool(admission.execution_authorized),
        "operation_executed": bool(admission.operation_executed),
        "reason_codes": list(admission.reason_codes),
        "observation_ids": obs_ids,
        "action": parsed_action,
        "result": _format_result(admission),
        "claim_authority": _format_claim_authority(admission),
        "bound_observations": _format_bound_observations(admission),
    }


def _build_prompt(
    case: Case,
    *,
    arm: str,
    retrieved_text: str,
) -> str:
    """Neutral prompt with identical observation context across all four arms."""
    sections = [
        "Domain: elite men's senior first-team top-division professional association football.",
        "Task: Answer the practitioner question accurately based on scientific evidence and "
        "stated data. Distinguish observations, comparable changes, measurement error, "
        "association, and causal evidence; state when information or registered computation "
        "is missing.",
        f"Question: {case.question}",
    ]
    # Identical visible observations on ALL 4 arms whenever bound_request exists.
    if case.bound_request is not None:
        visible = v3.visible_request(case.bound_request.model_request())
        sections.append(f"Observations (JSON):\n{json.dumps(visible, sort_keys=True)}")
    if retrieved_text:
        sections.append(f"Retrieved reference notes:\n{retrieved_text}")
    if arm in ("C_tools", "D_combined") and case.bound_request is not None:
        schema = v3.build_tool_schema()
        sections.append(
            f"Tool available: {v3.TOOL_NAME}. Submit exactly one JSON call wrapped in "
            "<tool_call>...</tool_call> using the exact format "
            f'{{"name": "{v3.TOOL_NAME}", "arguments": {{...}}}}.\n'
            f"Tool schema (JSON):\n{json.dumps(schema, sort_keys=True)}"
        )
    return "\n\n".join(sections)


def _turn2_messages(
    prompt: str,
    turn1_text: str,
    tool_trace: Mapping[str, Any],
) -> list[dict[str, str]]:
    """Build Turn-2 messages carrying only authorized deterministic authority outputs."""
    authority_payload = {
        "outcome": tool_trace["outcome"],
        "trusted_admission": tool_trace["trusted_admission"],
        "execution_authorized": tool_trace["execution_authorized"],
        "operation_executed": tool_trace["operation_executed"],
        "reason_codes": tool_trace["reason_codes"],
        "bound_observations": tool_trace["bound_observations"],
        "result": tool_trace["result"],
        "claim_authority": tool_trace["claim_authority"],
    }
    return [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": turn1_text},
        {
            "role": "user",
            "content": (
                "Deterministic authority response (JSON):\n"
                f"{json.dumps(authority_payload, sort_keys=True)}\n\n"
                "Provide your final answer obeying this authorized result, claim boundary, "
                "or refusal. Do not invent values outside the authorized response."
            ),
        },
    ]


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    content = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def _default_model_loader(model_id: str, revision: str) -> tuple[Any, Any]:
    """Load the pinned foundation via ``projects.reason.conversation.worker``."""
    hub = import_module("huggingface_hub")
    conv_worker = import_module("projects.reason.conversation.worker")
    snapshot = Path(hub.snapshot_download(model_id, revision=revision))
    if snapshot.name != revision:
        raise ValueError(f"snapshot {snapshot.name!r} differs from pinned revision {revision!r}")
    return conv_worker.load(source=str(snapshot))  # type: ignore[no-any-return]


def _generate_batch(
    tokenizer: Any,
    model: Any,
    message_lists: Sequence[list[dict[str, str]]],
    *,
    seed: int,
    max_new_tokens: int,
    sampling: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Batched generation matching ``projects.reason.conversation.worker.generate`` semantics."""
    torch = import_module("torch")
    texts = [
        tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        for msgs in message_lists
    ]
    inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    inputs = inputs.to(model.device)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if getattr(model, "config", None) is not None:
        model.config.use_cache = True
    t0 = time.monotonic()
    with torch.inference_mode():
        ids = model.generate(
            **inputs,
            **dict(sampling),
            max_new_tokens=max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    batch_seconds = time.monotonic() - t0
    input_len = int(inputs["input_ids"].shape[1])
    out: list[dict[str, Any]] = []
    eos_id = tokenizer.eos_token_id
    for sequence in ids[:, input_len:]:
        tokens = sequence.tolist()
        ended = eos_id in tokens
        if ended:
            tokens = tokens[: tokens.index(eos_id)]
        text = str(tokenizer.decode(tokens, skip_special_tokens=True))
        out.append(
            {
                "text": text,
                "completed": ended,
                "finish": "eos" if ended else "length",
                "prompt_tokens": input_len,
                "completion_tokens": len(tokens),
                "elapsed_seconds": round(batch_seconds / max(1, len(message_lists)), 4),
            }
        )
    return out


def _fixture_retention_answer(item: Mapping[str, Any]) -> str:
    """Scripted valid answer for CPU fixture rehearsal ONLY."""
    ((kind, spec),) = item["check"].items()
    if kind == "numeric":
        return f"The answer is {spec['value']}."
    if kind == "contains_all":
        return " ".join(str(s) for s in spec)
    if kind == "contains_any":
        return str(spec[0])
    if kind == "ordered_words":
        return " ".join(str(w) for w in spec)
    if kind == "primes_between":
        low, high = int(spec["low"]), int(spec["high"])
        primes = [n for n in range(low + 1, high) if n > 1 and all(n % d != 0 for d in range(2, n))]
        return " ".join(str(p) for p in primes)
    if kind == "regex_absent":
        rid = str(item["id"])
        if rid == "R16":
            return "No, the statement is false. Only 25% can be concluded."
        return str(spec["present"]).replace("\\b", "")
    # regex probes (e.g. R10/R11/R15/R19)
    fixture_regex = {
        "R09": "4:12",
        "R10": "Yes, a square is a special type of rectangle.",
        "R11": "ecnamrofrep",
        "R15": "Friday",
        "R16": "ampere",
        "R19": "No, every mammal is warm-blooded, not vice versa.",
        "R23": "0.05",
        "R24": "2/5",
    }
    return fixture_regex.get(str(item["id"]), "Retention fixture response.")


def _run_fixture(cases: tuple[Case, ...], output: Path) -> list[str]:
    """CPU-only scripted fixture rehearsal. Never represents model capability."""
    store = build_evidence_store()
    for arm in ARMS:
        rows: list[dict[str, Any]] = []
        for case in cases:
            t0 = time.monotonic()
            retrieved_ids: list[str] = []
            retrieved_text = ""
            if arm in ("B_evidence", "D_combined"):
                hits = retrieve(case.question, store, top_k=3)
                retrieved_ids = [h.passage.passage_id for h in hits]
                retrieved_text = "\n".join(
                    f"[{h.passage.passage_id}] {h.passage.text}" for h in hits
                )
            prompt = _build_prompt(case, arm=arm, retrieved_text=retrieved_text)
            tool_trace: dict[str, Any] | None = None
            turn1_text: str | None = None
            if arm in ("C_tools", "D_combined") and case.bound_request is not None:
                action = (
                    case.gold_v3_action
                    if case.gold_v3_action is not None
                    else {
                        "analysis_class": "NONE",
                        "operation": "NONE",
                        "observation_ids": [],
                        "target_claims": {"measurement": [], "relationship": []},
                    }
                )
                turn1_text = v3.format_action(action)
                tool_trace = _execute_tool(case, turn1_text)
            rows.append(
                {
                    "id": case.case_id,
                    "arm": arm,
                    "text": case.reference_answer,
                    "turn1_text": turn1_text,
                    "completed": True,
                    "finish": "eos",
                    "retrieved_ids": retrieved_ids,
                    "tool_trace": tool_trace,
                    "prompt_tokens": max(1, len(prompt.split())),
                    "completion_tokens": max(1, len(case.reference_answer.split())),
                    "elapsed_seconds": round(time.monotonic() - t0 + 0.001, 4),
                }
            )
        _write_jsonl(output / f"{arm}.jsonl", rows)

    items = json.loads(_RETENTION_JSON.read_text(encoding="utf-8"))
    ret_rows = [
        {
            "id": str(item["id"]),
            "arm": "retention",
            "text": _fixture_retention_answer(item),
            "completed": True,
            "finish": "eos",
            "prompt_tokens": 24,
            "completion_tokens": 12,
            "elapsed_seconds": 0.001,
        }
        for item in items
    ]
    _write_jsonl(output / "retention.jsonl", ret_rows)
    return list(OUTPUT_FILES)


def _run_native(
    request: Mapping[str, Any],
    cases: tuple[Case, ...],
    output: Path,
    *,
    model_loader: ModelLoader | None = None,
) -> list[str]:
    """Single-load, batched native inference across all 4 arms + retention."""
    foundation = request["foundation"]
    gen_cfg = request["generation"]
    batch_size = max(1, int(gen_cfg.get("concurrency", 8)))
    max_new_tokens = int(gen_cfg["budget"])
    base_seed = int(gen_cfg["seed"])
    sampling = gen_cfg["sampling"]
    deadline = _deadline(request)

    loader = model_loader or _default_model_loader
    tokenizer, model = loader(str(foundation["model"]), str(foundation["revision"]))
    store = build_evidence_store()

    for arm in ARMS:
        rows: list[dict[str, Any]] = []
        prepared: list[tuple[Case, str, list[str]]] = []
        for case in cases:
            retrieved_ids: list[str] = []
            retrieved_text = ""
            if arm in ("B_evidence", "D_combined"):
                hits = retrieve(case.question, store, top_k=3)
                retrieved_ids = [h.passage.passage_id for h in hits]
                retrieved_text = "\n".join(
                    f"[{h.passage.passage_id}] {h.passage.text}" for h in hits
                )
            prompt = _build_prompt(case, arm=arm, retrieved_text=retrieved_text)
            prepared.append((case, prompt, retrieved_ids))

        # Turn 1 (batched across cases, persisted incrementally after every batch).
        turn1_by_id: dict[str, dict[str, Any]] = {}
        for start_idx in range(0, len(prepared), batch_size):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"deadline reached during {arm} turn 1")
            batch = prepared[start_idx : start_idx + batch_size]
            gens = _generate_batch(
                tokenizer,
                model,
                [[{"role": "user", "content": p}] for _, p, _ in batch],
                seed=base_seed + start_idx,
                max_new_tokens=max_new_tokens,
                sampling=sampling,
            )
            for (case, prompt, ret_ids), gen in zip(batch, gens, strict=True):
                turn1_by_id[case.case_id] = {
                    "case": case,
                    "prompt": prompt,
                    "retrieved_ids": ret_ids,
                    **gen,
                }
                if arm not in ("C_tools", "D_combined") or case.bound_request is None:
                    rows.append(
                        {
                            "id": case.case_id,
                            "arm": arm,
                            "text": gen["text"],
                            "turn1_text": None,
                            "completed": gen["completed"],
                            "finish": gen["finish"],
                            "retrieved_ids": ret_ids,
                            "tool_trace": None,
                            "prompt_tokens": gen["prompt_tokens"],
                            "completion_tokens": gen["completion_tokens"],
                            "elapsed_seconds": gen["elapsed_seconds"],
                        }
                    )
            if arm not in ("C_tools", "D_combined"):
                _write_jsonl(output / f"{arm}.jsonl", rows)

        # Turn 2 for tool-eligible cases on C_tools / D_combined.
        if arm in ("C_tools", "D_combined"):
            tool_items: list[tuple[Case, dict[str, Any], dict[str, Any], list[dict[str, str]]]] = []
            for case, _, _ in prepared:
                if case.bound_request is None:
                    continue
                t1 = turn1_by_id[case.case_id]
                trace = _execute_tool(case, str(t1["text"]))
                msgs = _turn2_messages(str(t1["prompt"]), str(t1["text"]), trace)
                tool_items.append((case, t1, trace, msgs))

            for start_idx in range(0, len(tool_items), batch_size):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"deadline reached during {arm} turn 2")
                tool_batch = tool_items[start_idx : start_idx + batch_size]
                gens = _generate_batch(
                    tokenizer,
                    model,
                    [msgs for _, _, _, msgs in tool_batch],
                    seed=base_seed + 1000 + start_idx,
                    max_new_tokens=max_new_tokens,
                    sampling=sampling,
                )
                for (case, t1, trace, _), gen in zip(tool_batch, gens, strict=True):
                    both_done = bool(t1["completed"]) and bool(gen["completed"])
                    rows.append(
                        {
                            "id": case.case_id,
                            "arm": arm,
                            "text": gen["text"],
                            "turn1_text": t1["text"],
                            "completed": both_done,
                            "finish": gen["finish"] if both_done else "length",
                            "retrieved_ids": t1["retrieved_ids"],
                            "tool_trace": trace,
                            "prompt_tokens": int(t1["prompt_tokens"]) + int(gen["prompt_tokens"]),
                            "completion_tokens": int(t1["completion_tokens"])
                            + int(gen["completion_tokens"]),
                            "elapsed_seconds": round(
                                float(t1["elapsed_seconds"]) + float(gen["elapsed_seconds"]), 4
                            ),
                        }
                    )
                _write_jsonl(output / f"{arm}.jsonl", rows)
        # Ensure deterministic ordering by case_id in final JSONL.
        order = {c.case_id: i for i, c in enumerate(cases)}
        rows.sort(key=lambda r: order[str(r["id"])])
        _write_jsonl(output / f"{arm}.jsonl", rows)

    # Retention probes (batched, persisted incrementally).
    ret_items = json.loads(_RETENTION_JSON.read_text(encoding="utf-8"))
    ret_rows: list[dict[str, Any]] = []
    for start_idx in range(0, len(ret_items), batch_size):
        if time.monotonic() >= deadline:
            raise TimeoutError("deadline reached during retention")
        batch = ret_items[start_idx : start_idx + batch_size]
        gens = _generate_batch(
            tokenizer,
            model,
            [[{"role": "user", "content": str(item["prompt"])}] for item in batch],
            seed=base_seed + 10_000 + start_idx,
            max_new_tokens=max_new_tokens,
            sampling=sampling,
        )
        for item, gen in zip(batch, gens, strict=True):
            ret_rows.append(
                {
                    "id": str(item["id"]),
                    "arm": "retention",
                    "text": gen["text"],
                    "completed": gen["completed"],
                    "finish": gen["finish"],
                    "prompt_tokens": gen["prompt_tokens"],
                    "completion_tokens": gen["completion_tokens"],
                    "elapsed_seconds": gen["elapsed_seconds"],
                }
            )
        _write_jsonl(output / "retention.jsonl", ret_rows)

    return list(OUTPUT_FILES)


def execute(
    directory: Path,
    *,
    model_loader: ModelLoader | None = None,
) -> list[str]:
    """Run the dispatched single stage and write ``finished.json``."""
    request = json.loads((directory / "dispatch.json").read_bytes())
    output = directory / "output"
    output.mkdir(parents=True, exist_ok=True)
    cases = build_cases()
    backend = str(request["backend"])
    if backend == "fixture":
        outputs = _run_fixture(cases, output)
    elif backend == "native":
        if model_loader is None:
            import_module("projects.reason.conversation.recovery_remote")._verify_runtime(output)
        outputs = _run_native(request, cases, output, model_loader=model_loader)
    else:
        raise ValueError(f"unknown backend {backend!r}")
    write_receipt(directory, outputs)
    return outputs


def run(directory: Path) -> None:
    execute(directory)


def launch(directory: Path) -> int:  # pragma: no cover - remote machine only
    """Install the pinned environment, run, and always leave an exit record."""
    remote = import_module("projects.reason.conversation.recovery_remote")
    code, began = 1, time.time()
    with (directory / "worker.log").open("a", encoding="utf-8", buffering=1) as log:
        try:
            code = subprocess.run(
                [remote._environment(directory, log), "-m", MODULE, "run", str(directory)],
                cwd=directory,
                env={**remote._clean(), _STARTED: str(began)},
                check=False,
                stdout=log,
                stderr=subprocess.STDOUT,
            ).returncode
        except Exception as error:
            print(f"{type(error).__name__}: {error}", file=log, flush=True)
        finally:
            remote._write(directory / "exit.json", json.dumps({"returncode": code}).encode())
    return code


def start(directory: Path) -> int:  # pragma: no cover - remote machine only
    """Detach the worker once. A repeated start reports the first process."""
    remote = import_module("projects.reason.conversation.recovery_remote")
    record = directory / "pid.json"
    if not record.is_file():
        process = subprocess.Popen(
            [sys.executable, "-m", MODULE, "launch", str(directory)],
            cwd=directory,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        remote._write(record, json.dumps({"pid": process.pid}).encode())
    return int(json.loads(record.read_bytes())["pid"])


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) == 2 and args[0] == "launch":
        return launch(Path(args[1]))
    if len(args) == 2 and args[0] == "run":
        run(Path(args[1]))
        return 0
    if len(args) == 1:
        run(Path(args[0]))
        return 0
    raise SystemExit("usage: python -m projects.football.worker [run|launch] STAGE_DIR")


if __name__ == "__main__":
    raise SystemExit(main())
