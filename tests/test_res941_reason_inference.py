from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from projects.reason import gguf_profile
from projects.reason.contracts import Finding, Quantity, WorkedSolution
from projects.reason.environments import environments
from projects.reason.gguf_profile import PRIMARY_PROFILE, LocalGguf
from projects.reason.inference import (
    InferenceArm,
    InferenceBudget,
    InferenceStatus,
    run_reason,
)
from projects.reason.inference_protocol import build_prompt, parse_response
from projects.reason.inference_tools import ToolRequest, execute_tool
from projects.reason.supervision import _json, _prompt, _targets
from projects.reason.supervision_structures import _asymmetric, development_cases


class Tokenizer:
    eos_token = "<eos>"
    eos_token_id = 999_999
    pad_token_id = 999_998
    all_special_tokens: tuple[str, ...] = ()

    def __init__(self) -> None:
        self.eos_token_id = PRIMARY_PROFILE.native.candidate.eos[0]
        self._decoded: dict[int, str] = {}
        self._encoded: dict[str, int] = {}

    def get_added_vocab(self) -> dict[str, int]:
        return {}

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        assert kwargs["tokenize"] is False
        assert kwargs["add_generation_prompt"] is True
        assert kwargs["enable_thinking"] is False
        return messages[0]["content"] + "\n" + messages[1]["content"] + "\n<think>\n\n</think>\n"

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        if text.endswith(self.eos_token):
            text = text[: -len(self.eos_token)]
            return [*self.encode(text, add_special_tokens=False), self.eos_token_id]
        ids = []
        for start in range(0, len(text), 8):
            chunk = text[start : start + 8]
            token = self._encoded.setdefault(chunk, len(self._encoded) + 1)
            self._decoded[token] = chunk
            ids.append(token)
        return ids

    def decode(
        self,
        ids: list[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        assert not clean_up_tokenization_spaces
        return "".join(self._decoded[token] for token in ids if token != self.eos_token_id)


def _wire(solution: WorkedSolution) -> str:
    return json.dumps(
        _targets(solution)[1],
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def scripted_engine(
    monkeypatch: pytest.MonkeyPatch, outputs: list[str | Exception]
) -> tuple[LocalGguf, list[tuple[str, int, float]]]:
    tokenizer = Tokenizer()
    pending = list(outputs)
    calls: list[tuple[str, int, float]] = []
    engine = LocalGguf(PRIMARY_PROFILE, tokenizer, Path("/synthetic.sock"), 0, 0.0)

    def request(
        _socket: Path, path: str, payload: dict[str, Any], timeout: float
    ) -> dict[str, Any]:
        assert path == "/completion"
        output = pending.pop(0)
        from projects.reason.gguf_profile import ContextTruncatedError

        if isinstance(output, ContextTruncatedError):
            return {"truncated": True}
        if isinstance(output, Exception):
            raise output
        cap = payload["n_predict"]
        token_ids = tokenizer.encode(output, add_special_tokens=False)
        stop = "eos"
        if len(token_ids) + 1 > cap:
            token_ids = token_ids[:cap]
            stop = "limit"
        else:
            token_ids.append(PRIMARY_PROFILE.native.candidate.eos[0])
        calls.append(
            (
                tokenizer.decode(
                    payload["prompt"], skip_special_tokens=False, clean_up_tokenization_spaces=False
                ),
                cap,
                timeout,
            )
        )
        return {
            "tokens": token_ids,
            "stop_type": stop,
            "tokens_predicted": len(token_ids),
            "tokens_evaluated": len(payload["prompt"]),
            "truncated": False,
            "timings": {"prompt_ms": 1, "predicted_per_second": 1.0},
        }

    monkeypatch.setattr(gguf_profile, "_request", request)
    return engine, calls


def test_scripted_pinned_runtime_verifies_c04_without_model_artifacts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = environments()[0]
    expected = case.worked_solutions[0]
    engine, calls = scripted_engine(monkeypatch, [_wire(expected)])
    result = run_reason(engine, case)
    assert result.status is InferenceStatus.VERIFIED
    assert result.solution is not None and result.solution.task_hash == expected.task_hash
    assert result.verification is not None
    assert result.generations[0].output_tokens == (len(_wire(expected)) + 7) // 8 + 1
    assert result.context_tokens == result.prompt_tokens + result.output_tokens
    assert len(calls) == 1
    assert calls[0][2] <= PRIMARY_PROFILE.native.timeout_seconds


def test_candidate_parser_rebinds_task_and_refuses_missing_duplicate_or_extra_bindings() -> None:
    case = environments()[0]
    solution = case.worked_solutions[0]
    parsed = parse_response(case.task, InferenceArm.DIRECT, _wire(solution))
    assert isinstance(parsed, WorkedSolution)
    assert parsed.task_hash == solution.task_hash
    payload = json.loads(_wire(solution))
    payload["endpoint_bindings"].pop(next(iter(payload["endpoint_bindings"])))
    with pytest.raises(ValueError, match="endpoint bindings"):
        parse_response(case.task, InferenceArm.DIRECT, json.dumps(payload))
    payload = json.loads(_wire(solution))
    payload["claim_bindings"]["unexpected"] = "step"
    with pytest.raises(ValueError, match="claim bindings"):
        parse_response(case.task, InferenceArm.DIRECT, json.dumps(payload))
    claims_case = next(item for item in environments() if item.task.claims)
    worked = json.loads(_wire(claims_case.worked_solutions[0]))
    worked["answer"]["claims"].pop()
    with pytest.raises(ValueError, match="claim response"):
        parse_response(claims_case.task, InferenceArm.DIRECT, json.dumps(worked))
    repeated = json.loads(_wire(solution))
    repeated["steps"].append(repeated["steps"][0])
    with pytest.raises(ValueError, match="duplicate step ID"):
        parse_response(case.task, InferenceArm.DIRECT, json.dumps(repeated))
    with pytest.raises(ValueError, match="duplicate JSON key"):
        parse_response(
            case.task, InferenceArm.DIRECT, '{"steps":[],"steps":[],"endpoints":[],"claims":[]}'
        )


@pytest.mark.parametrize(
    ("output", "status"),
    [
        ('{"steps":[],"endpoints":[],"claims":[]}', InferenceStatus.MALFORMED),
        ('{"steps":[],"endpoints":[],"claims":[],"gold":true}', InferenceStatus.MALFORMED),
        ('{"tool":{"value":1e-9999999999999999999999999}}', InferenceStatus.MALFORMED),
        ('{"tool":{"value":1e999}}', InferenceStatus.MALFORMED),
    ],
)
def test_malformed_candidates_fail_closed(
    output: str, status: InferenceStatus, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = run_reason(scripted_engine(monkeypatch, [output])[0], environments()[0])
    assert result.status is status
    assert result.solution is None
    assert result.verification is None


def test_wrong_math_is_rejected_by_independent_verifier(monkeypatch: pytest.MonkeyPatch) -> None:
    case = environments()[0]
    solution = case.worked_solutions[0]
    answer = solution.endpoints[0].step_id
    steps = list(solution.steps)
    index = next(i for i, step in enumerate(steps) if step.id == answer)
    original = steps[index].result
    assert isinstance(original, Quantity)
    steps[index] = replace(steps[index], result=replace(original, magnitude=12345))
    bad = replace(solution, steps=tuple(steps))
    engine, _ = scripted_engine(monkeypatch, [_wire(bad)])
    result = run_reason(engine, case)
    assert result.status is InferenceStatus.REJECTED
    assert result.solution is not None and result.solution.task_hash == bad.task_hash
    assert result.verification is None


def test_budget_caps_generation_and_context_and_classifies_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = environments()[0]
    output = _wire(case.worked_solutions[0])
    limited = run_reason(
        scripted_engine(monkeypatch, [output])[0],
        case,
        budget=InferenceBudget(max_output_tokens=8),
    )
    assert limited.generations[0].output_limit == 8
    assert limited.status is InferenceStatus.TRUNCATED
    prompt_limited = run_reason(
        scripted_engine(monkeypatch, [output])[0],
        case,
        budget=InferenceBudget(max_context_tokens=1),
    )
    assert prompt_limited.status is InferenceStatus.BUDGET_EXHAUSTED
    assert not prompt_limited.generations


def test_engine_timeout_and_truncation_are_not_reported_as_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = environments()[0]
    timeout = run_reason(scripted_engine(monkeypatch, [TimeoutError("synthetic timeout")])[0], case)
    assert timeout.status is InferenceStatus.BUDGET_EXHAUSTED
    assert timeout.verification is None
    from projects.reason.gguf_profile import ContextTruncatedError

    truncated_engine, _ = scripted_engine(monkeypatch, [ContextTruncatedError("synthetic")])
    truncated = run_reason(truncated_engine, case)
    assert truncated.status is InferenceStatus.TRUNCATED


def test_seeded_or_non_public_case_is_rejected_before_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = environments()[0]
    from projects.reason.supervision_structures import VERSION

    case = replace(case, scenario=replace(case.scenario, seed=7, version=VERSION))
    engine, calls = scripted_engine(monkeypatch, [])
    with pytest.raises(ValueError, match="public engineering case"):
        run_reason(engine, case)
    assert not calls


def test_tool_requests_are_task_scoped_and_non_cancellable() -> None:
    case = environments()[0]
    valid = ToolRequest({"operation": "calculate", "input_ids": ["mass"], "expression": "mass"})
    receipt = execute_tool(case.task, valid, arm="autonomous")
    assert receipt.result is not None
    for payload in (
        {"operation": "calculate", "input_ids": ["not-an-input"], "expression": "not-an-input"},
        {"operation": "execute-code", "input_ids": ["early"], "expression": "early"},
        {
            "operation": "calculate",
            "input_ids": ["early"],
            "expression": {"operator": "divide", "operands": ["early", "zero"]},
        },
    ):
        refused = execute_tool(case.task, ToolRequest(payload), arm="autonomous")
        assert refused.status == "rejected" and refused.result is None
    assert execute_tool(case.task, valid, arm="direct").result is None
    assert execute_tool(case.task, valid, arm="autonomous", prior=(receipt,)).status == "executed"


def test_oracle_receipts_are_explicit_precomputed_and_bound_to_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = environments()[0]
    solution = case.worked_solutions[0]
    answer, _ = _targets(solution)
    # Oracle payloads remain opaque until the task-scoped deterministic tool checks them.
    engine, calls = scripted_engine(monkeypatch, [_wire(solution)])
    result = run_reason(
        engine,
        case,
        arm=InferenceArm.ORACLE,
        oracle=(
            ToolRequest({"operation": "calculate", "input_ids": ["mass"], "expression": "mass"}),
        ),
    )
    assert answer["endpoints"]
    assert result.arm is InferenceArm.ORACLE
    assert result.tools
    assert result.status is InferenceStatus.VERIFIED
    assert result.generations
    assert '"trusted_prior"' in calls[0][0]


def test_autonomous_tool_turn_is_counted_and_publicly_replayed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = environments()[0]
    tool = {"operation": "calculate", "input_ids": ["mass"], "expression": "mass"}
    engine, calls = scripted_engine(
        monkeypatch, [json.dumps({"tool": tool}), _wire(case.worked_solutions[0])]
    )
    result = run_reason(engine, case, arm=InferenceArm.AUTONOMOUS)
    assert result.status is InferenceStatus.VERIFIED
    assert [item.status for item in result.tools] == ["executed"]
    assert len(result.generations) == 2
    assert result.generations[0].prior_tool_turns == 0
    assert result.generations[1].prior_tool_turns == 1
    assert '"history"' in calls[0][0] and '"result":{"unit":"kg","value":75}' in calls[1][0]


def test_autonomous_invalid_tool_request_is_recorded_without_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = environments()[0]
    tool = {"operation": "execute-code", "input_ids": ["mass"], "expression": "mass"}
    engine, _ = scripted_engine(
        monkeypatch, [json.dumps({"tool": tool}), _wire(case.worked_solutions[0])]
    )
    result = run_reason(engine, case, arm=InferenceArm.AUTONOMOUS)
    assert result.status is InferenceStatus.VERIFIED
    assert result.tools[0].status == "rejected"
    assert result.tools[0].result is None


def test_autonomous_tool_budget_denial_is_visible_and_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = environments()[0]
    tool = {"operation": "calculate", "input_ids": ["mass"], "expression": "mass"}
    engine, _ = scripted_engine(monkeypatch, [json.dumps({"tool": tool})])
    result = run_reason(
        engine,
        case,
        arm=InferenceArm.AUTONOMOUS,
        budget=InferenceBudget(max_tool_turns=0),
    )
    assert result.status is InferenceStatus.BUDGET_EXHAUSTED
    assert result.tools[0].status == "budget-denied"
    assert len(result.generations) == 1


def test_invalid_arm_or_oracle_arguments_refuse_without_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = environments()[0]
    engine, calls = scripted_engine(monkeypatch, [])
    with pytest.raises(ValueError, match="oracle requests"):
        run_reason(engine, case, arm=InferenceArm.ORACLE)
    assert not calls


def test_public_worked_targets_replay_all_claims_and_alternate_derivations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for case in (*environments(), *environments(7), _asymmetric(), *development_cases()):
        assert build_prompt(case.task, InferenceArm.DIRECT).encode() == _json(_prompt(case.task))
        for solution in case.worked_solutions:
            engine, _ = scripted_engine(monkeypatch, [_wire(solution)])
            result = run_reason(engine, case)
            expected_status = (
                InferenceStatus.REFUSAL
                if any(claim.refusal is not None for claim in solution.claims)
                else InferenceStatus.VERIFIED
            )
            assert result.status is expected_status
            assert result.verification is not None
            assert set(result.verification.verified_steps) == {step.id for step in solution.steps}
            assert result.solution is not None
            assert {claim.id for claim in result.solution.claims} == {
                claim.id for claim in case.task.claims
            }


def test_forged_step_binding_cannot_verify(monkeypatch: pytest.MonkeyPatch) -> None:
    case = environments()[0]
    original = case.worked_solutions[0]
    forged = replace(
        original, steps=(replace(original.steps[0], input_ids=("forged",)), *original.steps[1:])
    )
    engine, _ = scripted_engine(monkeypatch, [_wire(forged)])
    result = run_reason(engine, case)
    assert result.status is InferenceStatus.REJECTED
    assert len(result.generations) == 1 and result.verification is None


def test_hidden_references_and_oracle_operands_cannot_enter_model_selected_prompts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = environments()[0]
    endpoint, *rest = case.reference.endpoints
    different_reference = replace(
        case.reference, endpoints=(replace(endpoint, expected=Finding("private-sentinel")), *rest)
    )
    altered = replace(case, reference=different_reference, worked_solutions=())
    oracle = execute_tool(
        case.task,
        ToolRequest({"operation": "calculate", "input_ids": ["mass"], "expression": "mass"}),
        arm="oracle",
    )
    with pytest.raises(ValueError, match="task and arm"):
        build_prompt(case.task, InferenceArm.AUTONOMOUS, (oracle,))

    for arm in (InferenceArm.DIRECT, InferenceArm.AUTONOMOUS):
        output = _wire(case.worked_solutions[0])
        engine, original_calls = scripted_engine(monkeypatch, [output])
        assert run_reason(engine, case, arm=arm).status is InferenceStatus.VERIFIED
        engine, altered_calls = scripted_engine(monkeypatch, [output])
        assert run_reason(engine, altered, arm=arm).status is InferenceStatus.REJECTED
        assert original_calls[0][0] == altered_calls[0][0]
        assert "private-sentinel" not in altered_calls[0][0]


def test_iterative_turns_charge_cumulative_context_output_and_generation_budgets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = environments()[0]
    add = {"operator": "add", "operands": ["early", "late"]}
    impulse = json.dumps(
        {
            "tool": {
                "operation": "calculate",
                "input_ids": ["early", "late"],
                "expression": add,
            }
        }
    )
    velocity = json.dumps(
        {
            "tool": {
                "operation": "calculate",
                "input_ids": ["early", "late", "mass"],
                "expression": {"operator": "divide", "operands": [add, "mass"]},
            }
        }
    )
    output = _wire(case.worked_solutions[0])
    engine, calls = scripted_engine(monkeypatch, [impulse, velocity, output])
    result = run_reason(engine, case, arm=InferenceArm.AUTONOMOUS)
    assert result.status is InferenceStatus.VERIFIED
    assert len(calls) == len(result.generations) == 3
    assert [receipt.prior_tool_turns for receipt in result.generations] == [0, 1, 2]
    quantities = [receipt.result for receipt in result.tools]
    assert [item.magnitude for item in quantities if isinstance(item, Quantity)] == [180, 2.4]
    first, second, _ = result.generations
    cumulative_before_second_output = (
        first.prompt_tokens + first.charged_output_tokens + second.prompt_tokens
    )

    for budget in (
        InferenceBudget(max_context_tokens=cumulative_before_second_output),
        InferenceBudget(max_output_tokens=first.charged_output_tokens),
        InferenceBudget(max_generations=1),
    ):
        engine, calls = scripted_engine(monkeypatch, [impulse])
        limited = run_reason(engine, case, arm=InferenceArm.AUTONOMOUS, budget=budget)
        assert limited.status is InferenceStatus.BUDGET_EXHAUSTED
        assert len(calls) == len(limited.generations) == len(limited.tools) == 1
        assert limited.context_tokens <= budget.max_context_tokens
        assert limited.output_tokens <= budget.max_output_tokens


def test_failed_backend_turn_reserves_full_output_allowance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, _ = scripted_engine(monkeypatch, [OSError("synthetic transport failure")])
    result = run_reason(engine, environments()[0], budget=InferenceBudget(max_output_tokens=37))
    assert result.status is InferenceStatus.RUNTIME_ERROR
    assert len(result.generations) == 1
    assert result.generations[0].output_tokens is None
    assert result.output_tokens == 37
    assert result.context_tokens == result.prompt_tokens + 37


def test_noncanonical_oracle_request_leaves_rejected_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, calls = scripted_engine(monkeypatch, [])
    result = run_reason(
        engine,
        environments()[0],
        arm=InferenceArm.ORACLE,
        oracle=(ToolRequest({"operation": "calculate", "bad": float("nan")}),),
    )
    assert result.status is InferenceStatus.REJECTED
    assert len(result.tools) == 1 and result.tools[0].status == "rejected"
    assert not calls and not result.generations
