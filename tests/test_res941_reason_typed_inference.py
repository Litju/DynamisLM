"""Synthetic engineering coverage for the typed C06 engine boundary."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from projects.reason import inference_tools
from projects.reason.contracts import (
    ClaimRequest,
    ClaimResponse,
    EndpointAnswer,
    EndpointReference,
    Input,
    Quantity,
    ReasonTask,
    ReferenceSet,
    Relation,
    Step,
    StepKind,
    WorkedSolution,
)
from projects.reason.environments import CALCULATION
from projects.reason.inference import InferenceArm, InferenceStatus, run_typed_reason
from projects.reason.inference_tools import ToolRequest, execute_tool

from dynamislm.analysis import (
    AnalysisAuthorizationRequest,
    AnalysisClass,
    AnalysisEstimandLevel,
    AnalysisLevelIdentity,
    AnalysisUnitOfAnalysis,
)
from dynamislm.longitudinal.statistics import StatisticalResult
from dynamislm.longitudinal.statistics.registry import RES69_ABSOLUTE_CHANGE_OPERATION
from dynamislm.measurement.cmj.registry import METER
from dynamislm.measurement.identity import InstanceIdentifier
from dynamislm.measurement.result import ScalarValue
from dynamislm.provenance.models import EvidenceReference
from dynamislm.serialization import canonical_hash
from test_longitudinal_statistics import _entries, _support
from test_res941_reason_inference import _wire, scripted_engine


@pytest.fixture
def typed_case() -> tuple[ReasonTask, AnalysisAuthorizationRequest, ReferenceSet, WorkedSolution]:
    support = _support(_entries((1.0, 1.25), prefix="synthetic-res941"))
    observations = tuple(entry.observation for entry in support.included_entries)
    task = ReasonTask(
        "synthetic-typed-change",
        "Find the change in metres from baseline to followup.",
        tuple(
            Input(name, obs)
            for name, obs in zip(("baseline", "followup"), observations, strict=True)
        ),
        ("change",),
        operations=(RES69_ABSOLUTE_CHANGE_OPERATION,),
    )
    analysis = AnalysisAuthorizationRequest(
        request_id=InstanceIdentifier("analysis-authorization-request", "synthetic-res941"),
        analysis_class=AnalysisClass.SCALAR_ABSOLUTE_CHANGE,
        support=support,
        support_reference=None,
        observations=observations,
        identity_hashes=(),
        comparability_decisions=(),
        requested_level=AnalysisLevelIdentity(
            unit_of_analysis=AnalysisUnitOfAnalysis.ATHLETE,
            estimand_level=AnalysisEstimandLevel.WITHIN_ATHLETE,
            subject_key="athlete_id",
            clustering_keys=("session_id",),
        ),
        evidence_applicability=None,
        context_references=(),
    )
    result = Quantity(0.25, METER)
    refs = ReferenceSet(
        canonical_hash(task), (EndpointReference("change", result, EvidenceReference(CALCULATION)),)
    )
    solution = WorkedSolution(
        canonical_hash(task),
        (
            Step(
                "difference",
                StepKind.COMPUTATION,
                result,
                ("baseline", "followup"),
                operation=RES69_ABSOLUTE_CHANGE_OPERATION,
            ),
        ),
        (EndpointAnswer("change", "difference"),),
    )
    return task, analysis, refs, solution


class SyntheticChangeVerifier:
    """Independent synthetic fixture authority using the stipulated one-quarter metre change."""

    identity = CALCULATION

    def check_step(self, task: ReasonTask, step: Step, dependencies: tuple[Step, ...]) -> bool:
        return (
            task.id == "synthetic-typed-change"
            and step.kind is StepKind.COMPUTATION
            and step.operation == RES69_ABSOLUTE_CHANGE_OPERATION
            and step.input_ids == ("baseline", "followup")
            and step.result == Quantity(0.25, METER)
            and step.expression is None
            and not dependencies
        )

    def equivalent(
        self, task: ReasonTask, step: Step, dependencies: tuple[Step, ...], expected: Relation
    ) -> bool:
        return False

    def check_claim(
        self,
        task: ReasonTask,
        request: ClaimRequest,
        response: ClaimResponse,
        support: tuple[Input | Step, ...],
    ) -> bool:
        return False


def test_typed_registered_operation_and_verification(
    monkeypatch: pytest.MonkeyPatch,
    typed_case: tuple[ReasonTask, AnalysisAuthorizationRequest, ReferenceSet, WorkedSolution],
) -> None:
    task, analysis, refs, solution = typed_case
    tool_response = json.dumps(
        {
            "tool": {
                "operation": RES69_ABSOLUTE_CHANGE_OPERATION.stable_id,
                "input_ids": ["baseline", "followup"],
            }
        }
    )
    engine, calls = scripted_engine(monkeypatch, [tool_response, _wire(solution)])
    result = run_typed_reason(
        engine,
        task,
        refs,
        SyntheticChangeVerifier(),
        arm=InferenceArm.AUTONOMOUS,
        authorization_request=analysis,
    )
    assert result.status is InferenceStatus.VERIFIED
    assert result.verification is not None
    assert len(result.tools) == 1 and len(result.generations) == 2
    tool = result.tools[0]
    assert isinstance(tool.result, StatisticalResult)
    assert tool.result.estimate("change").value == 0.25
    assert tool.result.operation == RES69_ABSOLUTE_CHANGE_OPERATION
    assert tool.task_hash == result.task_hash
    assert "0.25" not in calls[0][0]
    assert "0.25" in calls[1][0]


def test_no_dispatch_without_exact_typed_scope_and_operands(
    monkeypatch: pytest.MonkeyPatch,
    typed_case: tuple[ReasonTask, AnalysisAuthorizationRequest, ReferenceSet, WorkedSolution],
) -> None:
    task, analysis, _, _ = typed_case

    def unexpected_dispatch(*args: object, **kwargs: object) -> None:
        pytest.fail("ineligible request reached the RES-69 engine")

    monkeypatch.setattr(inference_tools, "calculate_absolute_change", unexpected_dispatch)
    operation = RES69_ABSOLUTE_CHANGE_OPERATION.stable_id
    normal = ToolRequest({"operation": operation, "input_ids": ["baseline", "followup"]})
    reversed_pair = ToolRequest({"operation": operation, "input_ids": ["followup", "baseline"]})
    baseline, followup = analysis.observations
    forged = replace(baseline, result=replace(baseline.result, value=ScalarValue(99.0)))
    forged_task = replace(task, inputs=(Input("baseline", forged), task.inputs[1]))
    for selected_task, request, context in (
        (task, normal, None),
        (replace(task, operations=()), normal, analysis),
        (task, reversed_pair, analysis),
        (forged_task, normal, replace(analysis, observations=(forged, followup))),
        (
            replace(task, inputs=(Input("baseline", Quantity(1, METER)), task.inputs[1])),
            normal,
            analysis,
        ),
    ):
        receipt = execute_tool(
            selected_task,
            request,
            arm="autonomous",
            authorization_request=context,
        )
        assert receipt.status == "rejected"
        assert receipt.result is None
