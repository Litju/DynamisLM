from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
from projects.reason.contracts import ReasonTask
from projects.reason.environments import environments
from projects.reason.evaluation_receipts import audit_inference_receipt
from projects.reason.gguf_profile import PRIMARY_PROFILE
from projects.reason.inference import (
    GenerationEvidence,
    GenerationReceipt,
    InferenceBudget,
    InferenceResult,
    InferenceStatus,
    RecordedInferenceResult,
    run_reason,
    run_typed_reason,
)
from projects.reason.inference_protocol import InferenceArm, build_prompt
from projects.reason.inference_tools import ToolRequest, execute_tool
from projects.reason.local_profile import encode_prompt

from dynamislm.serialization import canonical_hash
from test_res941_reason_inference import scripted_engine
from test_res941_reason_typed_inference import SyntheticChangeVerifier
from test_res941_reason_typed_inference import typed_case as _typed_case_fixture


class SyntheticTokenizer:
    eos_token = "<|im_end|>"
    eos_token_id = PRIMARY_PROFILE.native.candidate.eos[0]
    all_special_tokens = (eos_token, "<|im_start|>")

    def get_added_vocab(self) -> dict[str, int]:
        return {"<|im_start|>": 151644, "<|im_end|>": self.eos_token_id}

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: object) -> str:
        assert kwargs == {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": False,
        }
        return messages[0]["content"] + "\n" + messages[1]["content"] + "\n<think>\n\n</think>\n\n"

    def encode(self, content: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        if content.endswith(self.eos_token):
            return [ord(char) for char in content[: -len(self.eos_token)]] + [self.eos_token_id]
        return [ord(char) for char in content]

    def decode(self, ids: tuple[int, ...], **kwargs: object) -> str:
        assert kwargs["clean_up_tokenization_spaces"] is False
        return "".join(chr(token) for token in ids if token != self.eos_token_id)


def test_oracle_tool_receipt_is_replayed_and_exposes_computation_without_credit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = environments()[0]
    task = case.task
    request = ToolRequest(
        {
            "operation": "calculate",
            "input_ids": ["early", "late"],
            "expression": {"operator": "subtract", "operands": ["late", "early"]},
        }
    )
    receipt = execute_tool(task, request, arm="oracle")
    engine, calls = scripted_engine(monkeypatch, [])
    result = run_reason(
        engine,
        case,
        arm=InferenceArm.ORACLE,
        oracle=(request,),
        budget=InferenceBudget(max_context_tokens=1),
        record_evidence=True,
    )
    assert not calls and result.status is InferenceStatus.BUDGET_EXHAUSTED

    audited = audit_inference_receipt(task, result, engine.tokenizer, oracle_requests=(request,))

    assert audited.status == "audited"
    assert audited.tool_turns[0].outcome == "executed-replayed"
    assert audited.replayed_tools == (receipt,)
    assert audited.earned_tool_credit is False


def test_tool_receipt_mutation_fails_closed_at_replay_stage() -> None:
    task = environments()[0].task
    request = ToolRequest(
        {
            "operation": "calculate",
            "input_ids": ["early", "late"],
            "expression": {"operator": "subtract", "operands": ["late", "early"]},
        }
    )
    receipt = execute_tool(task, request, arm="oracle")
    forged = replace(receipt, result=None)
    result = RecordedInferenceResult(
        InferenceArm.ORACLE,
        canonical_hash(task),
        PRIMARY_PROFILE.identity,
        InferenceBudget(),
        InferenceStatus.BUDGET_EXHAUSTED,
        "synthetic scripted stop",
        None,
        None,
        (),
        (forged,),
        0.01,
        generation_evidence=(),
    )

    audited = audit_inference_receipt(task, result, SimpleNamespace(), oracle_requests=(request,))

    assert audited.status == "rejected"
    assert audited.failure_stage == "tool-replay"
    assert audited.earned_tool_credit is False


def test_result_task_identity_mismatch_is_rejected_before_replay() -> None:
    task = environments()[0].task
    result = RecordedInferenceResult(
        InferenceArm.DIRECT,
        "sha256:" + "0" * 64,
        PRIMARY_PROFILE.identity,
        InferenceBudget(),
        InferenceStatus.BUDGET_EXHAUSTED,
        "synthetic scripted stop",
        None,
        None,
        (),
        (),
        0.01,
        generation_evidence=(),
    )

    audited = audit_inference_receipt(task, result, SimpleNamespace())

    assert audited.status == "rejected"
    assert audited.failure_stage == "identity"


def test_legacy_c06_result_shape_is_not_implicitly_treated_as_audited() -> None:
    task = environments()[0].task
    legacy = InferenceResult(
        InferenceArm.DIRECT,
        canonical_hash(task),
        PRIMARY_PROFILE.identity,
        InferenceBudget(),
        InferenceStatus.BUDGET_EXHAUSTED,
        "synthetic scripted stop",
        None,
        None,
        (),
        (),
        0.01,
    )

    audited = audit_inference_receipt(task, legacy, SimpleNamespace())

    assert not hasattr(legacy, "generation_evidence")
    assert audited.status == "rejected"
    assert audited.failure_stage == "identity"


def test_malformed_model_candidate_remains_auditable_evidence() -> None:
    task = ReasonTask("synthetic-audit", "What is the answer?", (), ("answer",))
    tokenizer = SyntheticTokenizer()
    prompt = build_prompt(task, InferenceArm.DIRECT, ())
    prompt_ids = tuple(encode_prompt(tokenizer, PRIMARY_PROFILE.native, prompt))
    response = "not json"
    output_ids = tuple(tokenizer.encode(response + tokenizer.eos_token, add_special_tokens=False))
    budget = InferenceBudget()
    cap = min(
        PRIMARY_PROFILE.native.generation_limit,
        PRIMARY_PROFILE.native.context_limit - len(prompt_ids),
        budget.max_output_tokens,
        budget.max_context_tokens - len(prompt_ids),
    )
    generation = GenerationReceipt(
        1,
        0,
        canonical_hash(prompt),
        canonical_hash(list(prompt_ids)),
        len(prompt_ids),
        cap,
        len(output_ids),
        canonical_hash(list(output_ids)),
        canonical_hash(response),
        "eos",
        0.01,
    )
    result = RecordedInferenceResult(
        InferenceArm.DIRECT,
        canonical_hash(task),
        PRIMARY_PROFILE.identity,
        budget,
        InferenceStatus.MALFORMED,
        "response does not conform to the protocol",
        None,
        None,
        (generation,),
        (),
        0.02,
        generation_evidence=(GenerationEvidence(prompt, prompt_ids, response, output_ids),),
    )

    audited = audit_inference_receipt(task, result, tokenizer)

    assert audited.status == "audited"
    assert audited.candidate_outcomes == ("malformed-candidate",)
    assert audited.charged_output_tokens == len(output_ids)
    assert audited.earned_tool_credit is False


def test_registered_absolute_change_request_replays_exact_authorization_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dynamislm.longitudinal.statistics.registry import RES69_ABSOLUTE_CHANGE_OPERATION

    task, authorization, refs, _ = _typed_case_fixture.__wrapped__()  # type: ignore[attr-defined]
    assert isinstance(task, ReasonTask)
    request = ToolRequest(
        {
            "operation": RES69_ABSOLUTE_CHANGE_OPERATION.stable_id,
            "input_ids": ["baseline", "followup"],
        }
    )
    receipt = execute_tool(
        task,
        request,
        arm="oracle",
        authorization_request=authorization,
    )
    engine, calls = scripted_engine(monkeypatch, [])
    result = run_typed_reason(
        engine,
        task,
        refs,
        SyntheticChangeVerifier(),
        arm=InferenceArm.ORACLE,
        oracle=(request,),
        budget=InferenceBudget(max_context_tokens=1),
        authorization_request=authorization,
        record_evidence=True,
    )
    assert not calls and result.status is InferenceStatus.BUDGET_EXHAUSTED

    audited = audit_inference_receipt(
        task,
        result,
        engine.tokenizer,
        oracle_requests=(request,),
        authorization_request=authorization,
    )

    assert audited.status == "audited"
    assert audited.tool_turns[0].outcome == "executed-replayed"
    assert audited.tool_turns[0].request == request
    assert audited.replayed_tools[0].authorization_hash == receipt.authorization_hash
    assert audited.replayed_tools[0].estimator == receipt.estimator
    assert audited.earned_tool_credit is False
