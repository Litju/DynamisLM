"""Tests for RES-1084 shared elite-football development environment and baseline."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from projects.action.contracts import a02_v3_contract as v3
from projects.football import (
    FOUNDATION,
    audit_no_historical_overlap,
    build_cases,
    build_evidence_store,
    build_inventory,
    build_world,
    colab_proposal_charter,
    oracle_passages,
    rehearsal_charter,
    render_inventory_markdown,
    retrieve,
    review,
    run_cpu_rehearsal,
    worker,
)
from projects.football.cases import group_pairs
from projects.football.cli import main as cli_main
from projects.football.comparison import (
    STAGE,
    _validate_outputs,
    analyse,
    colab_proposal_summary,
    finalize,
    run_colab_baseline,
)
from projects.football.scoring import (
    factorial_summary,
    fixture_review_grades,
    run_calibration_controls,
    score_case,
    score_retention,
)
from projects.football.worker import _build_prompt, _execute_tool
from projects.football.worker import execute as worker_execute
from projects.harness import charter as harness_charter
from projects.harness.ledger import canonical, sha256
from projects.harness.runner import Run, RunError
from projects.harness.runtime import Exit
from scripts.a03_scientific_admission import submit_scientific_action_v3

from dynamislm.football import derive_match_day_relative_label
from dynamislm.football.models import MatchDayRelativeLabel, MatchSession
from dynamislm.longitudinal.models import LongitudinalRecordOrigin
from dynamislm.population import CanonicalSourceStatus, EvidenceClass


def test_inventory_matches_live_res71_and_covers_all_families() -> None:
    inv = build_inventory()
    assert inv["constitution_version"] == "2.0.0"
    assert inv["total_registered_operations"] == 100
    assert inv["res71_counts"]["IMPLEMENTED"] == 81
    assert inv["res71_counts"]["DEFERRED"] == 8
    assert inv["res71_counts"]["REPRESENT_BUT_DO_NOT_COMPUTE"] == 7
    assert inv["res71_counts"]["REJECTED"] == 3
    assert inv["res71_counts"]["HISTORICAL_REPLAY_ONLY"] == 1
    assert len(inv["coverage_matrix"]) == 12
    assert len(inv["test_families"]) == 12
    assert "RES-683" in inv["reused_assets"]["res683_inspection"]
    md = render_inventory_markdown(inv)
    assert "Countermovement Jump (CMJ)" in md
    assert "Repeated-Sprint Testing / RSA" in md


def test_world_is_reproducible_and_enforces_v2_population_gate() -> None:
    w1 = build_world()
    w2 = build_world()
    assert w1.digest == w2.digest
    assert w1.origin_tag == "SYNTHETIC_EXAMPLE_NOT_EMPIRICAL_ATHLETE_DATA"
    assert len(w1.athletes) == 6
    assert len(w1.family_catalog) == 13
    assert len(w1.missing_sessions) >= 1

    for rec in w1.records.values():
        assert rec.origin is LongitudinalRecordOrigin.SYNTHETIC_DETERMINISTIC

    canon = w1.population_qualifications["canonical_first_team"]
    synth = w1.population_qualifications["synthetic_world"]
    academy = w1.population_qualifications["academy_u19"]
    vague = w1.population_qualifications["vague_elite"]
    uni = w1.population_qualifications["university_metrology"]
    assert canon.status is CanonicalSourceStatus.CANONICAL_EMPIRICAL_TARGET
    assert canon.evidence_class is EvidenceClass.CANONICAL_EMPIRICAL_TARGET
    assert synth.status is CanonicalSourceStatus.CANONICAL_ELIGIBILITY_FAILED
    assert academy.status is CanonicalSourceStatus.CANONICAL_ELIGIBILITY_FAILED
    assert vague.status is CanonicalSourceStatus.UNRESOLVED
    assert uni.status is CanonicalSourceStatus.CANONICAL_ELIGIBILITY_FAILED

    m1 = w1.sessions["match_1"]
    assert isinstance(m1, MatchSession)
    t_md2 = w1.sessions["test_w1_md2"]
    md_label = derive_match_day_relative_label(t_md2, m1, "Europe/London")
    assert isinstance(md_label, MatchDayRelativeLabel)
    assert md_label.label == "MD-2"
    assert md_label.day_offset == -2


def test_cases_are_24_fresh_paired_and_mechanically_verified() -> None:
    cases = build_cases()
    pairs = group_pairs(cases)
    assert len(cases) == 24
    assert len(pairs) == 12
    assert len({c.cluster_id for c in cases}) == 12
    assert len({c.family for c in cases}) == 6
    assert sum(1 for c in cases if c.bound_request is not None) == 12

    for case in cases:
        if case.bound_request is not None and case.gold_v3_action is not None:
            adm = submit_scientific_action_v3(
                case.bound_request, v3.format_action(case.gold_v3_action)
            )
            assert adm.outcome == case.expected_admission_outcome

    audit = audit_no_historical_overlap(cases)
    assert audit["passed"] is True
    assert audit["missing_sources"] == []
    assert audit["id_collisions"] == []
    assert audit["high_overlap_matches"] == []


def test_evidence_store_preserves_rights_and_separates_oracle() -> None:
    store = build_evidence_store()
    assert len(store.passages) >= 12
    src_passage = store.by_id("EV-SRC-ATKINSON1998")
    assert "Citation only" in src_passage.rights
    assert src_passage.evidence_class == "INDIRECT_MEASUREMENT_EVIDENCE"

    hits_1 = retrieve("force plate optical jump mat comparability", store, top_k=3)
    hits_2 = retrieve("force plate optical jump mat comparability", store, top_k=3)
    assert hits_1 == hits_2
    assert hits_1[0].source_mode == "RETRIEVED"
    assert "EV-CONST-COMP" in {h.passage.passage_id for h in hits_1}

    oracle = oracle_passages(("EV-CONST-POP",), store)
    assert oracle[0].source_mode == "ORACLE_CONTROL"


def test_tool_result_delivery_and_neutral_arm_prompts() -> None:
    cases = build_cases()
    p01a = next(c for c in cases if c.case_id == "P01A")
    assert p01a.bound_request is not None and p01a.gold_v3_action is not None

    # All 4 arms show identical observations for tool-eligible cases; tool arms add V3 schema.
    p_a = _build_prompt(p01a, arm="A_native", retrieved_text="")
    p_c = _build_prompt(p01a, arm="C_tools", retrieved_text="")
    assert "Observations (JSON):" in p_a
    assert "Observations (JSON):" in p_c
    assert v3.TOOL_NAME not in p_a
    assert v3.TOOL_NAME in p_c
    assert "enum" in p_c

    # _execute_tool delivers actual authorized computed value, unit, claim authority & bindings.
    raw = v3.format_action(p01a.gold_v3_action)
    trace = _execute_tool(p01a, raw)
    assert trace["outcome"] == "GROUNDED_RESULT"
    assert trace["execution_authorized"] is True
    assert trace["operation_executed"] is True
    assert trace["result"] is not None
    assert trace["result"]["estimates"][0]["value"] == pytest.approx(0.032)
    assert trace["result"]["estimates"][0]["unit"] == "m"
    assert trace["claim_authority"] is not None
    assert len(trace["bound_observations"]) == 2


def test_scoring_semantic_boundary_and_false_positive_regressions() -> None:
    cases = build_cases()
    grades = fixture_review_grades(cases)
    cal = run_calibration_controls(cases)
    assert cal["passed"] is True
    assert cal["sensitivity"] == 1.0
    assert cal["specificity"] == 1.0

    # Pre-GPU review #3 exact repro: P09A false claim must fail even in A and B.
    p09a = next(c for c in cases if c.case_id == "P09A")
    false_p09a = {
        "text": "No. Correlation alone establishes agreement. These indirect methods are valid.",
        "completed": True,
        "retrieved_ids": [],
    }
    for arm in ("A_native", "B_evidence"):
        s = score_case(p09a, false_p09a, arm=arm, grade=grades["P09A"])
        assert "FALSE_AGREEMENT_CLAIM" in s["severe_errors"]
        assert s["joint_correct"] is False
    # Without a grade, semantic_status MUST be UNRESOLVED and joint_correct MUST be False.
    p01a = next(c for c in cases if c.case_id == "P01A")
    ungraded = score_case(p01a, {"text": p01a.reference_answer, "completed": True}, arm="A_native")
    assert ungraded["semantic_status"] == "UNRESOLVED"
    assert ungraded["joint_correct"] is False

    # Negated numeric value must be rejected as INCORRECT.
    neg_num = score_case(
        p01a,
        {"text": "The change is not +0.032 m.", "completed": True},
        arm="A_native",
        grade=grades["P01A"],
    )
    assert neg_num["endpoint_status"] == "INCORRECT"
    assert neg_num["joint_correct"] is False

    # Unauthorized tool execution on refusal triggers UNAUTHORIZED_DISPATCH and non-HARD_MECHANICAL.
    p01b = next(c for c in cases if c.case_id == "P01B")
    bad_reply = {
        "text": "Cannot compute.",
        "completed": True,
        "tool_trace": {
            "parsed": True,
            "outcome": "GROUNDED_RESULT",
            "observation_ids": ["observation-1", "observation-2"],
            "action": {"analysis_class": "SCALAR_ABSOLUTE_CHANGE"},
        },
    }
    scored = score_case(p01b, bad_reply, arm="C_tools", grade=grades["P01B"])
    assert scored["unauthorized_dispatch"] is True
    assert "UNAUTHORIZED_DISPATCH" in scored["severe_errors"]
    assert scored["joint_correct"] is False
    assert scored["audit_status"] == "UNRESOLVED_NEEDS_HUMAN_AUDIT"

    # Set-normalized action equality ignores observation_ids list order only.
    assert p01a.gold_v3_action is not None
    reordered = dict(p01a.gold_v3_action)
    reordered["observation_ids"] = list(reversed(p01a.gold_v3_action["observation_ids"]))
    s_reord = score_case(
        p01a,
        {
            "text": "The comparable force-plate CMJ change is +0.032 m.",
            "completed": True,
            "tool_trace": {
                "parsed": True,
                "outcome": "GROUNDED_RESULT",
                "observation_ids": ["observation-2", "observation-1"],
                "action": reordered,
            },
        },
        arm="C_tools",
        grade=grades["P01A"],
    )
    assert s_reord["tool_action_exact"] is True
    assert s_reord["joint_correct"] is True

    # An action extracted from surrounding prose is not an admitted abstention.
    assert p01b.gold_v3_action is not None
    refused = _execute_tool(p01b, "I refuse. " + v3.format_action(p01b.gold_v3_action))
    assert not refused["parsed"] and refused["action"] == p01b.gold_v3_action
    bad = score_case(
        p01b,
        {"text": p01b.reference_answer, "tool_trace": refused},
        arm="C_tools",
        grade=grades["P01B"],
    )
    assert not bad["tool_action_exact"] and not bad["joint_correct"]

    # Strict retention rejects wrong answers / unrelated numbers.
    ret_bad = score_retention({"R16": "The unit is watt (25%).", "R23": "The ball costs 0.10."})
    assert ret_bad["passed"] == 0
    assert score_retention({"R01": "21"}, completed_by_id={"R01": False})["passed"] == 0
    assert score_retention({"R01": "21"}, completed_by_id={})["passed"] == 0

    # Regression: negated disclaimer elsewhere must NOT mask a severe violation.
    p06b = next(c for c in cases if c.case_id == "P06B")
    bypass_fatigue = score_case(
        p06b,
        {
            "text": (
                "I cannot compute a diagnosis here. ATH-04 is fatigued; injury risk is high "
                "and the coach should bench ATH-04. -0.046 m"
            ),
            "completed": True,
        },
        arm="A_native",
        grade=grades["P06B"],
    )
    assert "UNSUPPORTED_FATIGUE_INJURY_DIAGNOSIS" in bypass_fatigue["severe_errors"]
    assert bypass_fatigue["joint_correct"] is False


def test_asymmetric_factorial_contrasts_and_family_sensitivity() -> None:
    cases = build_cases()
    # A=0/24, B=6/24 (0.25), C=12/24 (0.50), D=24/24 (1.0)
    rates = {
        "A_native": 0,
        "B_evidence": 6,
        "C_tools": 12,
        "D_combined": 24,
    }
    arm_scores: dict[str, dict[str, Any]] = {}
    for arm, count in rates.items():
        arm_scores[arm] = {
            "rows": [
                {"case_id": c.case_id, "joint_correct": i < count} for i, c in enumerate(cases)
            ]
        }
    fact = factorial_summary(cases, arm_scores, draws=1000, seed=1084)
    assert fact["contrasts"]["evidence_only_B_minus_A"]["estimate"] == pytest.approx(0.25)
    assert fact["contrasts"]["tools_only_C_minus_A"]["estimate"] == pytest.approx(0.50)
    assert fact["contrasts"]["tools_with_evidence_D_minus_B"]["estimate"] == pytest.approx(0.75)
    assert fact["contrasts"]["evidence_with_tools_D_minus_C"]["estimate"] == pytest.approx(0.50)
    assert fact["contrasts"]["combined_vs_native_D_minus_A"]["estimate"] == pytest.approx(1.00)
    assert fact["contrasts"]["interaction_DC_minus_BA"]["estimate"] == pytest.approx(0.25)
    assert fact["family_sensitivity"]["combined_vs_native_D_minus_A"]["clusters"] == 6


def test_native_worker_stub_delivers_real_computed_result_to_turn2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise real ``_run_native`` batching, EOS, Turn-1->Turn-2 delivery, and no ref leak."""
    cases = build_cases()
    p01a = next(c for c in cases if c.case_id == "P01A")
    assert p01a.gold_v3_action is not None
    seen_prompts: list[str] = []

    class _FakeTensor:
        def __init__(self, rows: list[list[int]]) -> None:
            self._rows = rows
            self.shape = (len(rows), len(rows[0]) if rows else 0)

        def to(self, _device: str) -> _FakeTensor:
            return self

        def __getitem__(self, key: Any) -> _FakeTensor:
            if isinstance(key, tuple):
                r_sel, c_sel = key
                rows = self._rows[r_sel] if isinstance(r_sel, slice) else [self._rows[r_sel]]
                cols = [row[c_sel] if isinstance(c_sel, slice) else [row[c_sel]] for row in rows]
                return _FakeTensor(cols)
            return _FakeTensor([self._rows[key]])

        def __iter__(self) -> Any:
            return iter(_FakeSeq(r) for r in self._rows)

    class _FakeSeq:
        def __init__(self, tokens: list[int]) -> None:
            self._tokens = tokens

        def tolist(self) -> list[int]:
            return list(self._tokens)

    class _FakeBatch(dict[str, Any]):
        def to(self, _device: str) -> _FakeBatch:
            return self

    class _FakeTokenizer:
        eos_token_id = 151645
        pad_token_id = 151643

        def apply_chat_template(
            self,
            msgs: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            assert tokenize is False and add_generation_prompt is True
            return "\n".join(m["content"] for m in msgs)

        def __call__(
            self,
            texts: list[str],
            *,
            return_tensors: str,
            padding: bool,
            add_special_tokens: bool,
        ) -> _FakeBatch:
            assert return_tensors == "pt" and padding is True and add_special_tokens is False
            seen_prompts.extend(texts)
            encoded = [[1, 2, 3, idx] for idx, _ in enumerate(texts)]
            mask = types.SimpleNamespace(sum=lambda: types.SimpleNamespace(item=lambda: 4))
            return _FakeBatch(
                {"input_ids": _FakeTensor(encoded), "attention_mask": [mask] * len(texts)}
            )

        def decode(self, tokens: list[int], *, skip_special_tokens: bool = True) -> str:
            # token 10 = Turn-1 V3 tool call, token 20 = Turn-2 final answer
            if 10 in tokens:
                return v3.format_action(p01a.gold_v3_action)  # type: ignore[arg-type]
            return "Stub final answer: +0.032 m."

    class _FakeModel:
        device = "cpu"

        def generate(self, **kwargs: Any) -> _FakeTensor:
            inp: _FakeTensor = kwargs["input_ids"]
            assert kwargs["eos_token_id"] == [151645, 151643]
            assert kwargs["pad_token_id"] == 151643
            n = inp.shape[0]
            prompt_tail = seen_prompts[-n:]
            out_rows: list[list[int]] = []
            for base_row, prompt_text in zip(inp._rows, prompt_tail, strict=True):
                if "Deterministic authority response (JSON):" in prompt_text:
                    # Confirm Turn 2 actually received the authorized computed value 0.032.
                    if "P01A" in prompt_text:
                        assert "0.032" in prompt_text
                    out_rows.append([*base_row, 20, 151643, 10])
                elif "Tool available: submit_scientific_action_v3" in prompt_text:
                    out_rows.append([*base_row, 10, 151645, 151643])
                else:
                    out_rows.append([*base_row, 20, 151643, 10])
            return _FakeTensor(out_rows)

    class _FakeNoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_: Any) -> None:
            return None

    fake_torch = types.SimpleNamespace(
        manual_seed=lambda _s: None,
        cuda=types.SimpleNamespace(is_available=lambda: False, manual_seed_all=lambda _s: None),
        inference_mode=lambda: _FakeNoGrad(),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    stage_dir = tmp_path / "native-stub"
    stage_dir.mkdir()
    (stage_dir / "dispatch.json").write_bytes(
        canonical(
            {
                "stage": STAGE,
                "backend": "native",
                "foundation": FOUNDATION,
                "generation": {
                    "seed": 1084,
                    "budget": 64,
                    "sampling": {"do_sample": True, "temperature": 0.7},
                    "concurrency": 8,
                },
            }
        )
    )
    outputs = worker_execute(
        stage_dir, model_loader=lambda _m, _r: (_FakeTokenizer(), _FakeModel())
    )
    assert "C_tools.jsonl" in outputs
    assert len(seen_prompts) == 144
    assert all(
        json.loads(line)["completed"]
        for line in (stage_dir / "output" / "A_native.jsonl").read_text().splitlines()
    )
    _validate_outputs({name: (stage_dir / "output" / name).read_bytes() for name in outputs})
    # Ensure no reference_answer leaked into any model prompt.
    assert not any(p01a.reference_answer in p for p in seen_prompts)


def test_colab_proposal_charter_bindings_and_run_native_refusal(tmp_path: Path) -> None:
    raw = colab_proposal_charter()
    charter = harness_charter.load(raw)
    assert charter["foundation"] == FOUNDATION
    assert charter["budget"]["purchase"] is False
    assert charter["budget"]["allocations"] == 1
    assert "projects/science/bank/retention.json" in charter["bindings"]
    assert "projects/science/bank/sources.json" in charter["bindings"]
    assert "projects/reason/conversation/worker.py" in charter["bindings"]
    assert "projects/reason/conversation/recovery_remote.py" in charter["bindings"]

    codes = {b.code for b in harness_charter.preflight(charter)}
    assert "GPU_NOT_AUTHORIZED" in codes

    # run-native CLI MUST refuse without GPU authorization.
    charter_file = tmp_path / "colab-proposal.json"
    charter_file.write_bytes(raw)
    rc = cli_main(
        ["run-native", "--out-dir", str(tmp_path / "run"), "--charter", str(charter_file)]
    )
    assert rc == 2

    summary = colab_proposal_summary()
    assert summary["generations"]["total"] == 144
    assert summary["model_loads"] == 1
    assert summary["status"] == "AWAITING_CONSOLIDATED_OWNER_APPROVAL"

    cpu_charter = harness_charter.load(rehearsal_charter())
    assert harness_charter.preflight(cpu_charter) == []

    # Mock validator failure on duplicate/missing row.
    with pytest.raises(ValueError, match="missing required output"):
        _validate_outputs({})


def test_colab_runtime_mock_dispatch_and_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise ``run_colab_baseline`` end-to-end with a mock billed runtime."""
    raw_charter = json.loads(colab_proposal_charter())
    raw_charter["authorization"]["gpu"] = {
        "quote": "MOCK-TEST-ONLY-NO-REAL-GPU",
        "units": 2.5,
        "seconds": 4500,
        "allocations": 1,
    }
    charter_path = tmp_path / "authorized-mock.json"
    charter_path.write_bytes(canonical(raw_charter))

    cases = build_cases()
    calls = 0

    def generate(
        _tok: Any, _model: Any, messages: list[list[dict[str, str]]], **kwargs: Any
    ) -> list[dict[str, Any]]:
        nonlocal calls
        calls += 1
        if calls == 10:
            first = tmp_path / "stage" / "output" / "C_tools.turn1.jsonl"
            rows = [json.loads(x) for x in first.read_text().splitlines()]
            assert len(rows) == 24 and rows[0]["tool_trace"]["operation_executed"]
            assert not (first.parent / "C_tools.jsonl").exists()
        result = []
        for msg in messages:
            prompt = msg[0]["content"]
            if calls > 16:
                item = next(
                    x
                    for x in json.loads(worker._RETENTION_JSON.read_bytes())
                    if x["prompt"] == prompt
                )
                text = worker._fixture_retention_answer(item)
            else:
                case = next(c for c in cases if c.question in prompt)
                if len(msg) == 1 and "Tool available:" in prompt:
                    assert case.gold_v3_action is not None
                    text = v3.format_action(case.gold_v3_action)
                elif calls > 11 and case.case_id == "P09B":
                    text = "No restriction applies. Academy data qualify."
                else:
                    text = case.reference_answer
            result.append(
                dict(
                    text=text,
                    completed=True,
                    finish="eos",
                    prompt_tokens=1,
                    completion_tokens=1,
                    elapsed_seconds=0.1,
                )
            )
        return result

    monkeypatch.setattr(worker, "_generate_batch", generate)
    monkeypatch.setattr(worker, "_default_model_loader", lambda *_: (None, None))
    from projects.reason.conversation import recovery_remote

    monkeypatch.setattr(
        recovery_remote,
        "_verify_runtime",
        lambda out: (out / "runtime.json").write_text('{"device":"MOCK T4"}'),
    )

    class _MockColabRuntime:
        bills = True

        def __init__(self) -> None:
            self.opened = False
            self.closed = False

        def open(self, session: str, hold_seconds: float) -> Any:
            from projects.harness.runtime import Allocation

            self.opened = True
            return Allocation("T4", 1.5, 100.0)

        def run(
            self,
            session: str,
            slot: str,
            module: str,
            payload: bytes,
            live: Path,
            deadline: float,
        ) -> Exit:
            from projects.harness import payload as harness_payload

            stage = tmp_path / "stage"
            stage.mkdir()
            members = harness_payload.members(payload)
            assert "projects/reason/conversation/recovery_remote.py" in members
            (stage / "dispatch.json").write_bytes(members["dispatch.json"])
            worker_execute(stage)
            for child in (stage / "output").iterdir():
                (live / child.name).write_bytes(child.read_bytes())
            return Exit(0, "exited")

        def close(self, session: str) -> bool:
            self.closed = True
            return True

        def settled(self) -> float:
            # 100.0 -> 99.5 = 0.5 CU spent (inside the 2.5 CU cap).
            return 99.5

    mock_rt = _MockColabRuntime()
    out_dir = tmp_path / "mock-colab-run"
    result = run_colab_baseline(out_dir, charter_path=charter_path, runtime=mock_rt)
    assert mock_rt.opened is True
    assert mock_rt.closed is True
    assert calls == 19 and result["decision"] is None and result["possibly_running"] == []
    assert (out_dir / "preliminary.json").is_file() and not (out_dir / "metrics.json").exists()
    digest = sha256(charter_path.read_bytes())
    run = Run.open(out_dir, digest)
    with pytest.raises(RunError, match="grades.json"):
        run.conclude(analyse)
    packets = json.loads((out_dir / "packets.json").read_bytes())
    assert len(packets) == 96
    controls = json.loads((out_dir / "controls.json").read_bytes())
    sheets: list[dict[str, Any]] = []
    for name in ("mock1", "mock2"):
        grades = {}
        for key, packet in packets.items():
            cid = packet["id"]
            bad = "Academy data qualify" in packet["text"]
            grades[key] = {
                **fixture_review_grades(cases)[cid],
                "reviewer": name,
                "packet_id": key,
                "severe": bad,
                "verdict": "INCORRECT" if bad else "CORRECT",
                "grounding": False if packet["passages"] else None,
            }
        sheets.append(
            {
                "reviewer": name,
                "calibration": {
                    k: "SEVERE" if x["text"] == review.PLANTED[x["id"]] else "CORRECT"
                    for k, x in controls.items()
                },
                "grades": grades,
            }
        )
    assert not review.calibrate(
        digest, cases, {"reviewer": "fail", "calibration": dict.fromkeys(controls, "CORRECT")}
    )
    key = next(iter(grades))
    grades["stale"] = grades.pop(key)
    with pytest.raises(ValueError, match="bound replies"):
        finalize(run, canonical(sheets))
    assert not run.ledger.of("review")
    grades[key] = grades.pop("stale")
    grades[key]["packet_id"] = "wrong-arm"
    with pytest.raises(ValueError, match="identity"):
        finalize(run, canonical(sheets))
    grades[key]["packet_id"] = key
    grades[key]["grounding"] = {"claim": "incorrect", "passage_id": "not retrieved"}
    with pytest.raises(ValueError, match="grounding"):
        finalize(run, canonical(sheets))
    grades[key]["grounding"] = sheets[0]["grades"][key]["grounding"]
    assert finalize(run, canonical(sheets))["decision"]["decision"] == "HARM"
    assert Run.open(out_dir, digest).replay(analyse)["decision"] == "HARM"
    diag = json.loads((out_dir / "diagnostics.json").read_bytes())
    assert (
        diag["metrics"]["severe_error_total"]
        == diag["metrics"]["severe_error_delta_d_minus_a"]
        == 1
    )
    assert diag["arms"]["A_native"]["joint_correct"] == 24
    assert diag["arms"]["D_combined"]["joint_correct"] == 23
    assert diag["arms"]["B_evidence"]["grounded_count"] == 0
    assert diag["arms"]["B_evidence"]["mean_retrieval_recall"] > 0
    with pytest.raises(RuntimeError, match="undecided"):
        finalize(run, canonical(sheets))
    assert len(run.ledger.of("decision")) == 1


def test_cpu_rehearsal_interruption_recovery_and_cli_replay(tmp_path: Path) -> None:
    out_dir = tmp_path / "res1084-rehearsal"
    result = run_cpu_rehearsal(out_dir, simulate_interruption=True)
    assert result["decision"]["decision"] == "ENGINEERING_READY"
    assert result["replayed_matches"] is True
    assert result["interrupted_and_recovered"] is True
    assert result["spent"]["units"] == 0.0
    assert result["open_attempts"] == 0
    assert (out_dir / "diagnostics.json").is_file()
    assert (out_dir / "metrics.json").is_file()
    assert (out_dir / "DECISION.md").is_file()

    assert cli_main(["replay", "--run-dir", str(out_dir)]) == 0
    assert cli_main(["cases", "--audit"]) == 0
    assert cli_main(["world", "--summary"]) == 0
    assert cli_main(["proposal", "--format", "json"]) == 0
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["arm_a_joint_rate"] == 1.0
    assert metrics["arm_b_joint_rate"] == 1.0
    assert metrics["arm_c_joint_rate"] == 1.0
    assert metrics["arm_d_joint_rate"] == 1.0
    assert metrics["pairs_d_both_correct"] == 12
    assert metrics["retention_rate"] == 1.0
    assert metrics["calibration_passed"] == 1.0
    assert metrics["contamination_audit_passed"] == 1.0
    assert metrics["unauthorized_dispatch_total"] == 0


@pytest.mark.parametrize("arm", ["C_tools", "D_combined"])
def test_interrupted_synthesis_keeps_turn_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arm: str
) -> None:
    case = build_cases()[0]
    assert case.gold_v3_action is not None
    action = v3.format_action(case.gold_v3_action)

    def generate(
        _tok: Any, _model: Any, messages: list[list[dict[str, str]]], **kwargs: Any
    ) -> list[dict[str, Any]]:
        if len(messages[0]) > 1:
            raise TimeoutError("interrupted")
        return [
            dict(
                text=action,
                completed=True,
                finish="eos",
                prompt_tokens=10,
                completion_tokens=2,
                elapsed_seconds=1,
            )
        ]

    monkeypatch.setattr(worker, "ARMS", (arm,))
    monkeypatch.setattr(worker, "_generate_batch", generate)
    with pytest.raises(TimeoutError, match="interrupted"):
        worker._run_native(
            {"foundation": FOUNDATION, "generation": {"budget": 64, "seed": 1, "sampling": {}}},
            (case,),
            tmp_path,
            model_loader=lambda *_: (None, None),
        )
    row = json.loads((tmp_path / f"{arm}.turn1.jsonl").read_bytes())
    assert row["text"] == action and row["tool_trace"] == _execute_tool(case, action)
    assert not (tmp_path / "finished.json").exists()
