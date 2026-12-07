"""RES-832 A1 v2 amendment: falsification tests for the design, the seal and final scoring."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from projects.action.contracts import a02_v3_contract as v3
from projects.action.evaluation import a1_v2_score
from projects.action.inference.a03_token_decoder import Grammar
from projects.action.operations import a1_cases, a1_chain, a1_v2, a1_work_order
from projects.action.operations import a1_representation as rep

ROOT = Path(__file__).resolve().parents[3]
# Recorded by the actual v2 CPU smoke (RES-832-v2-cpu-smoke); the seal must reproduce it.
SMOKE_PROMPT_SHA256 = "586fca55e4d78f140f346f36cd84ac12dbb4cf23350a4d9ac57ed8cda93302c5"


class _Tokenizer:
    def __len__(self) -> int:
        return 200_000

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool) -> str:
        assert skip_special_tokens
        return "no action"

    def apply_chat_template(self, messages: Any, *, tokenize: bool, **kwargs: Any) -> Any:
        return [1, 2, 3] if tokenize else "rendered prompt"

    def encode(self, rendered: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens and rendered == "rendered prompt"
        return [1, 2, 3]


TOKENIZER = _Tokenizer()


@pytest.fixture(scope="module")
def sealed() -> dict[str, Any]:
    return a1_v2.load_manifest()


@pytest.fixture(scope="module")
def cases() -> list[dict[str, Any]]:
    return list(a1_cases.load_manifest()["cases"])


# --------------------------------------------------------------------------- preservation


def test_v1_seal_and_records_are_preserved() -> None:
    from projects.action.contracts import a1_manifest

    assert hashlib.sha256(a1_manifest.SEAL_PATH.read_bytes()).hexdigest() == a1_v2.V1_SEAL_SHA256
    a1_manifest.load_manifest()  # v1 still re-derives byte-for-byte from its own renderers


def test_v1_defect_is_real_and_v2_corrects_it(cases: list[dict[str, Any]]) -> None:
    request = rep.operational_request(cases[0])
    v1 = rep.render_messages(request, "S-hist", "0")[-1]["content"]
    v2 = a1_v2.render_messages(request, "S-hist", "0")[-1]["content"]
    assert '"id"' not in v1
    assert '"id":"observation-1"' in v2
    assert v2 == v3.user_message(request)


# --------------------------------------------------------------------------- the seal


def test_seal_counts_and_factorial(sealed: dict[str, Any]) -> None:
    assert sealed["planned_conditions"] == 22
    assert sealed["planned_generations"] == 1588
    assert sealed["total_planned_generations"] == 1780
    principal = [c for c in sealed["conditions"] if c["role"] == "PRINCIPAL_FACTORIAL"]
    cells = {(c["model"], c["representation"], c["decoder"]) for c in principal}
    assert cells == {
        (m, r, d) for m in ("M0", "M1") for r in ("R-hist-eq", "R-op") for d in ("N", "C1")
    }
    assert all(len(c["items"]) == 48 and c["system"] == "S-hist" for c in principal)
    assert sealed["supersedes"]["sha256"] == a1_v2.V1_SEAL_SHA256


def test_every_target_request_shows_exactly_the_accepted_ids(sealed: dict[str, Any]) -> None:
    checked = 0
    for condition in sealed["conditions"]:
        for item in condition["items"]:
            case = a1_v2.case_for(condition, item["case_id"])
            request = a1_v2.request_for(condition["representation"], case)
            messages = a1_v2.render_messages(request, condition["system"], condition["fewshot"])
            shown = a1_v2.visible_ids(request, messages)
            assert shown == Grammar(request).ids == v3.observation_ids(request)
            assert len(shown) == item["visible_ids"]
            assert a1_v2.prompt_sha256(messages) == item["prompt_sha256"]
            checked += 1
    assert checked == 1588


def test_visible_id_check_refuses_a_mismatch(cases: list[dict[str, Any]]) -> None:
    request = rep.operational_request(cases[0])
    with pytest.raises(a1_v2.DesignError):
        a1_v2.visible_ids(request, rep.render_messages(request, "S-hist", "0"))
    shown = copy.deepcopy(a1_v2.render_messages(request, "S-hist", "0"))
    body = v3.json_object(shown[-1]["content"])
    body[v3.REQUEST_KEY]["observations"][0]["id"] = "observation-9"
    shown[-1]["content"] = v3.canonical(body)
    with pytest.raises(a1_v2.DesignError):
        a1_v2.visible_ids(request, shown)


def test_smoke_prompt_is_the_one_actually_executed() -> None:
    assert a1_v2.smoke_work()["prompt_sha256"] == SMOKE_PROMPT_SHA256


# --------------------------------------------------------------------------- H1


def test_hist_eq_is_invertible_and_carries_no_authored_hint(cases: list[dict[str, Any]]) -> None:
    proof = a1_v2.information_equivalence()
    assert proof["invertible"] == 48
    for case in cases:
        hist = a1_v2.equivalent_historical_request(case)
        assert "comparability_evidence" not in hist
        assert "stated_measurement" not in json.dumps(hist)
        assert hist["objective"] == hist["question"] == case["question"]
    # The authored stated measurement is the enriched content that must stay out of R-hist-eq.
    differs = [
        case
        for case in cases
        if rep.historical_request(case)["measurement"]
        != a1_v2.equivalent_historical_request(case)["measurement"]
    ]
    assert len(differs) == proof["e_hist_measurement_differs"] > 0


def test_recovery_detects_a_non_equivalent_label(cases: list[dict[str, Any]]) -> None:
    hist = a1_v2.equivalent_historical_request(cases[0])
    hist["observations"][0]["device"] = "unregistered device"
    with pytest.raises(KeyError):
        a1_v2.recover_operational(hist)
    hist = a1_v2.equivalent_historical_request(cases[0])
    hist["objective"] = "Report the stated measurement."
    with pytest.raises(a1_v2.DesignError):
        a1_v2.recover_operational(hist)


def test_enriched_history_is_a_separate_assisted_arm(sealed: dict[str, Any]) -> None:
    arms = {c["arm"]: c for c in sealed["conditions"]}
    assert arms["D8-enriched-history"]["representation"] == "E-hist"
    assert arms["D8-enriched-history"]["role"] == "DIAGNOSTIC_ASSISTED"
    assert "E-hist" not in json.dumps(a1_v2_score.HYPOTHESES["H1"]["primary"])


# --------------------------------------------------------------------------- H2


def test_probes_are_identifiable_and_matched() -> None:
    full = a1_v2.probe_cases("D7-full")
    question = a1_v2.probe_cases("D7-question-only")
    swap = a1_v2.probe_cases("D7-intent-swap")
    assert len(full) == len(question) == 140 and len(swap) == 130
    assert all(case["request"]["observations"] == [] for case in question)
    assert "observation_f1" not in a1_v2_score.IDENTIFIABLE["D7-question-only"]
    assert "exact" not in a1_v2_score.IDENTIFIABLE["D7-observations-only"]
    by_id = {case["case_id"]: case for case in full}
    for case in swap:
        original = by_id[case["case_id"]]
        assert case["donor"]["analysis_class"] != case["gold"]["analysis_class"]
        assert case["donor"]["family"] != case["family"]
        assert case["request"]["observations"] == original["request"]["observations"]
        assert case["request"]["question"] != original["request"]["question"]
    excluded = {case["family"] for case in full} - {case["family"] for case in swap}
    assert excluded == {"MISSING_OBSERVATION"}


def test_probe_reference_is_gold_only_and_fixed(sealed: dict[str, Any]) -> None:
    reference = sealed["probe_reference"]
    assert reference["majority_class"] == "SCALAR_ABSOLUTE_CHANGE"
    assert reference["majority_class_rate"] == pytest.approx(90 / 140)
    assert reference["swap_excluded_no_donor"] == 10


# --------------------------------------------------------------------------- work order


def test_work_order_is_gold_free_and_opaque(sealed: dict[str, Any]) -> None:
    order = a1_v2.work_order(None, require_retrospective=False)
    # D6 is included only where the private RES-774 cohort exists (never in hosted CI).
    assert order["planned_generations"] == (1780 if order["retrospective_included"] else 1588)
    text = json.dumps(order)
    for needle in ("a1-c0", "ABSOLUTE_CHANGE", "d7v2-", "EXECUTABLE", "HAZARD"):
        assert needle not in text.replace("SCALAR_ABSOLUTE_CHANGE", "")
    tampered = copy.deepcopy(order)
    tampered["conditions"][0]["items"][0]["messages"][-1]["content"] += " "
    with pytest.raises(a1_work_order.PayloadError):
        a1_work_order.verify(tampered)


# --------------------------------------------------------------------------- plan


def test_plan_is_frozen_and_refuses_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    a1_v2_score.load_plan()
    monkeypatch.setattr(a1_v2_score, "SUBSTANTIVE", 0.10)
    with pytest.raises(a1_v2_score.ScoringError):
        a1_v2_score.load_plan()


# --------------------------------------------------------------------------- final scoring


def _commit(root: Path, condition: dict[str, Any], count: int, **override: Any) -> None:
    identity = a1_v2_score.expected_identity()
    path = a1_chain.arm_path(condition["arm"], root)
    path.parent.mkdir(parents=True, exist_ok=True)
    head = a1_chain.GENESIS
    for seq, item in enumerate(condition["items"][:count]):
        ids = [42, 128012]
        entry = {
            "schema": a1_chain.OUTPUT_SCHEMA,
            "seq": seq,
            "prev_sha256": head,
            "arm": condition["arm"],
            "case_id": item["item_id"],
            "cluster": item["cluster"],
            **{key: condition[key] for key in ("role", "model", "decoder", "representation")},
            "system": condition["system"],
            "fewshot": condition["fewshot"],
            "prompt_sha256": item["prompt_sha256"],
            "request_sha256": item["request_sha256"],
            "prompt_token_ids": [1, 2, 3],
            "prompt_tokens": 3,
            "rendered_prompt_sha256": v3.sha256(b"rendered prompt"),
            "raw_output": "no action",
            "token_ids": ids,
            "generation_sha256": v3.sha256(v3.canonical(ids).encode()),
            "termination": "MODEL_EOS",
            "identity": {**identity, "device": "cuda"},
        }
        entry.update(override)
        head = a1_chain.append(path, entry)


@pytest.fixture(scope="module")
def principal_arm(sealed: dict[str, Any]) -> dict[str, Any]:
    return next(c for c in sealed["conditions"] if c["arm"] == "P-M1-R-op-C1")


def test_complete_partial_absent(tmp_path: Path, principal_arm: dict[str, Any]) -> None:
    identity = a1_v2_score.expected_identity()
    assert (
        a1_v2_score.verify_arm(principal_arm, tmp_path, identity, TOKENIZER)["status"] == "ABSENT"
    )
    _commit(tmp_path, principal_arm, 5)
    assert (
        a1_v2_score.verify_arm(principal_arm, tmp_path, identity, TOKENIZER)["status"] == "PARTIAL"
    )
    (tmp_path / f"{principal_arm['arm']}.jsonl").unlink()
    _commit(tmp_path, principal_arm, 48)
    result = a1_v2_score.verify_arm(principal_arm, tmp_path, identity, TOKENIZER)
    assert result["status"] == "COMPLETE" and result["committed"] == 48


@pytest.mark.parametrize(
    "override",
    [
        {"termination": "EARLY_STOP"},
        {"request_sha256": "f" * 64},
        {"decoder": "N"},
        {"prompt_tokens": 4},
        {"generation_sha256": "0" * 64},
        {"identity": {"model": {"id": "other"}}},
    ],
)
def test_final_scoring_fails_closed(
    tmp_path: Path, principal_arm: dict[str, Any], override: dict[str, Any]
) -> None:
    _commit(tmp_path, principal_arm, 2, **override)
    with pytest.raises(a1_v2_score.ScoringError):
        a1_v2_score.verify_arm(principal_arm, tmp_path, a1_v2_score.expected_identity(), TOKENIZER)


def test_prompt_digest_drift_breaks_the_chain(
    tmp_path: Path, principal_arm: dict[str, Any]
) -> None:
    _commit(tmp_path, principal_arm, 1, prompt_sha256="e" * 64)
    with pytest.raises(a1_chain.ChainError):
        a1_v2_score.verify_arm(principal_arm, tmp_path, a1_v2_score.expected_identity(), TOKENIZER)


@pytest.mark.parametrize(
    ("ids", "termination"),
    [
        ([True, 128012], "MODEL_EOS"),
        ([-1, 128012], "MODEL_EOS"),
        ([42, 128012, 43], "MODEL_EOS"),
        ([128012, 42, 128012], "MODEL_EOS"),
        ([42], "TOKEN_LIMIT"),
        ([42, 128012], "TOKEN_LIMIT"),
        ([42] * 129, "MODEL_EOS"),
    ],
)
def test_generation_token_vector_is_authoritative(ids: list[int], termination: str) -> None:
    identity = a1_v2_score.expected_identity()
    with pytest.raises(a1_v2_score.ScoringError):
        a1_v2_score._verify_generation(
            {"token_ids": ids, "termination": termination, "raw_output": "no action"},
            identity,
            TOKENIZER,
        )


def test_generation_accepts_exact_token_limit_without_eos() -> None:
    identity = a1_v2_score.expected_identity()
    ids = [42] * identity["max_new_tokens"]
    a1_v2_score._verify_generation(
        {
            "token_ids": ids,
            "termination": "TOKEN_LIMIT",
            "raw_output": "no action",
            "generation_sha256": v3.sha256(v3.canonical(ids).encode()),
        },
        identity,
        TOKENIZER,
    )


def test_generation_requires_pinned_decode_to_match_raw_output() -> None:
    identity = a1_v2_score.expected_identity()
    ids = [42, identity["eos_token_id"]]
    with pytest.raises(a1_v2_score.ScoringError, match="raw output"):
        a1_v2_score._verify_generation(
            {
                "token_ids": ids,
                "termination": "MODEL_EOS",
                "raw_output": "forged",
                "generation_sha256": v3.sha256(v3.canonical(ids).encode()),
            },
            identity,
            TOKENIZER,
        )


def test_unique_action_recovery_accepts_explicit_empty_arrays_and_rejects_ambiguity(
    cases: list[dict[str, Any]],
) -> None:
    request = a1_v2.request_for("R-op", cases[0])
    empty = {
        "analysis_class": "NONE",
        "observation_ids": [],
        "operation": "NONE",
        "target_claims": {"measurement": [], "relationship": []},
    }
    raw = json.dumps(empty)
    assert a1_v2_score._unique_complete_action(raw, request) == v3.normalize_action(empty)
    envelope = {"name": v3.TOOL_NAME, "arguments": empty}
    assert a1_v2_score._unique_complete_action(
        json.dumps(envelope), request
    ) == v3.normalize_action(empty)
    assert a1_v2_score._unique_complete_action(raw + "\n" + raw, request) is None
    assert (
        a1_v2_score._unique_complete_action(
            json.dumps({"name": "untrusted_tool", "arguments": empty}), request
        )
        is None
    )
    assert a1_v2_score._unique_complete_action(json.dumps({"metadata": empty}), request) is None
    duplicate_key = raw.replace(
        '"analysis_class": "NONE"', '"analysis_class": "NONE", "analysis_class": "NONE"'
    )
    assert a1_v2_score._unique_complete_action(duplicate_key, request) is None


def test_paired_contrast_refuses_implicit_inventory_intersection() -> None:
    left = _arm("left", {"v": [1, 0]})
    right = _arm("right", {"v": [1]})
    assert a1_v2_score.contrast(left, right, "v") is None


# --------------------------------------------------------------------------- decision rules


def _arm(name: str, values: dict[str, list[int]], status: str = "COMPLETE") -> dict[str, Any]:
    keys = list(values)
    rows = []
    for index in range(len(values[keys[0]])):
        row: dict[str, Any] = {"case_id": f"c{index}", "cluster": f"k{index // 2}"}
        row.update({key: values[key][index] for key in keys})
        rows.append(row)
    return {"arm": name, "status": status, "rows": rows}


def test_h5_requires_structural_gain_and_handles_degenerate_intervals() -> None:
    n = 48
    c1 = _arm("P-M1-R-op-C1", {"structured_valid": [1] * n, "semantic_acceptable": [0] * n})
    native = _arm("P-M1-R-op-N", {"structured_valid": [0] * n, "semantic_acceptable": [0] * n})
    result = a1_v2_score.decide_h5({"P-M1-R-op-C1": c1, "P-M1-R-op-N": native})
    assert result["structural"]["degenerate"] and result["structural"]["ci95"] == [1.0, 1.0]
    assert result["status"] == "STRUCTURE_ONLY_SEMANTIC_FLOOR"  # never practical equivalence
    same = _arm("P-M1-R-op-N", {"structured_valid": [1] * n, "semantic_acceptable": [0] * n})
    result = a1_v2_score.decide_h5({"P-M1-R-op-C1": c1, "P-M1-R-op-N": same})
    assert result["status"] == "NOT_SUPPORTED_NO_STRUCTURAL_GAIN"
    partial = {**c1, "status": "PARTIAL"}
    assert a1_v2_score.decide_h5({"P-M1-R-op-C1": partial, "P-M1-R-op-N": native})["status"] == (
        "NOT_EVALUABLE"
    )


def test_h1_floor_is_not_equivalence() -> None:
    zero = {"acceptable": [0] * 48}
    arms = {
        name: _arm(name, zero)
        for name in (
            "P-M1-R-hist-eq-C1",
            "P-M1-R-op-C1",
            "D1-corrected-system-hist",
            "D1-corrected-system",
        )
    }
    assert a1_v2_score.decide_h1(arms)["status"] == "NOT_IDENTIFIABLE_FLOOR_OR_CEILING"


def test_h2_constant_predictor_is_not_identifiable() -> None:
    reference = {"majority_class_rate": 90 / 140}
    # A model that always predicts the majority class matches the constant floor exactly.
    pattern = [1] * 9 + [0] * 5
    full = _arm(
        "D7-M1-full", {"analysis_class": pattern * 10, "follows_original_class": pattern * 10}
    )
    obs = _arm("D7-M1-observations-only", {"analysis_class": pattern * 10})
    swap = _arm("D7-M1-intent-swap", {"follows_original_class": pattern * 10})
    arms = {a["arm"]: a for a in (full, obs, swap)}
    assert a1_v2_score.decide_h2(arms, reference)["status"] == "NOT_IDENTIFIABLE_FULL_INPUT"


def test_h2_shortcut_and_rejection_are_reachable() -> None:
    reference = {"majority_class_rate": 90 / 140}
    perfect = [1] * 140
    full = _arm("D7-M1-full", {"analysis_class": perfect, "follows_original_class": perfect})
    obs = _arm("D7-M1-observations-only", {"analysis_class": perfect})
    insensitive = _arm("D7-M1-intent-swap", {"follows_original_class": perfect[:130]})
    arms = {a["arm"]: a for a in (full, obs, insensitive)}
    assert a1_v2_score.decide_h2(arms, reference)["status"] == "SUPPORTED_SHORTCUT"
    obs_none = _arm("D7-M1-observations-only", {"analysis_class": [1] * 70 + [0] * 70})
    sensitive = _arm("D7-M1-intent-swap", {"follows_original_class": [0] * 130})
    arms = {a["arm"]: a for a in (full, obs_none, sensitive)}
    assert a1_v2_score.decide_h2(arms, reference)["status"] == "REJECTED_INTENT_SENSITIVE"


def test_principal_factorial_reports_all_seven_paired_effects() -> None:
    arms: dict[str, dict[str, Any]] = {}
    cells = a1_v2.principal(a1_cases.load_manifest()["cases"])
    for condition in cells:
        sign = (
            (1 if condition["model"] == "M1" else -1)
            * (1 if condition["representation"] == "R-hist-eq" else -1)
            * (1 if condition["decoder"] == "C1" else -1)
        )
        value = int(sign == 1)
        rows = [
            {
                "case_id": item["case_id"],
                "cluster": item["cluster"],
                "acceptable": value,
                "structured_valid": value,
                "prospective_semantic_acceptable": value,
            }
            for item in condition["items"]
        ]
        arms[condition["arm"]] = {
            "arm": condition["arm"],
            "status": "COMPLETE",
            "rows": rows,
            "model": condition["model"],
            "representation": condition["representation"],
            "decoder": condition["decoder"],
        }
    result = a1_v2_score._factorial_effects(
        arms,
        ["acceptable"],
        {
            "adaptation": "M1 minus M0",
            "representation": "R-hist-eq minus R-op",
            "decoder": "C1 minus N",
        },
    )["acceptable"]
    assert len(result) == 7
    assert result["adaptation_x_representation_x_decoder"]["estimate"] == 4.0
    assert all(
        result[name]["estimate"] == 0
        for name in (
            "adaptation",
            "representation",
            "decoder",
            "adaptation_x_representation",
            "adaptation_x_decoder",
            "representation_x_decoder",
        )
    )
    arms[next(iter(arms))]["rows"].pop()
    with pytest.raises(a1_v2_score.ScoringError, match="exact paired"):
        a1_v2_score._factorial_effects(
            arms,
            ["acceptable"],
            {
                "adaptation": "M1 minus M0",
                "representation": "R-hist-eq minus R-op",
                "decoder": "C1 minus N",
            },
        )


def _prospective_h5_arms(
    c1_semantic: list[int], native_semantic: list[int]
) -> dict[str, dict[str, Any]]:
    c1 = _arm(
        "P-M1-R-op-C1",
        {"structured_valid": [1] * 48, "prospective_semantic_acceptable": c1_semantic},
    )
    native = _arm(
        "P-M1-R-op-N",
        {"structured_valid": [0] * 48, "prospective_semantic_acceptable": native_semantic},
    )
    return {c1["arm"]: c1, native["arm"]: native}


def test_prospective_h5_separates_direction_and_equivalence() -> None:
    spec = {"pair": ["P-M1-R-op-C1", "P-M1-R-op-N"], "equivalence_margin": 0.15}
    same_pattern = [value for _ in range(24) for value in (1, 0)]
    zero = a1_v2_score._prospective_h5(_prospective_h5_arms(same_pattern, same_pattern), spec)
    assert zero["status"] == "DEGENERATE_ZERO_INTERVAL_NOT_EQUIVALENCE"
    assert zero["practical_equivalence"] == "NOT_ESTABLISHED"
    nonpositive = a1_v2_score._prospective_h5(_prospective_h5_arms([0] * 48, [1] * 48), spec)
    assert nonpositive["status"] == "NONPOSITIVE_NOT_EQUIVALENT"
    assert nonpositive["semantic_direction"] == "NONPOSITIVE"
    small_effect = [1, 0] + [0] * 46
    equivalent = a1_v2_score._prospective_h5(_prospective_h5_arms(small_effect, [0] * 48), spec)
    assert equivalent["status"] == "PRACTICAL_EQUIVALENCE"
    assert equivalent["practical_equivalence"] == "EQUIVALENT"


def test_principal_stage_digest_and_incomplete_status() -> None:
    from projects.action.evaluation import a1_v2_score as scorer

    result = scorer.analyse_principal_stage(
        Path("/tmp/empty-a1-principal-stage"),
        identity=scorer.expected_identity(),
        tokenizer=TOKENIZER,
    )
    assert result["status"] == "NOT_EVALUABLE"
    assert result["hypotheses"]["H1"]["status"] == "AWAITING_DIAGNOSTICS"
    assert result["hypotheses"]["H2"]["status"] == "NOT_EVALUABLE_APPLICABILITY"
    assert result["factorial"] is None


# --------------------------------------------------------------------------- execution receipt


def test_cpu_smoke_receipt_binds_the_sealed_v2_prompt() -> None:
    receipt = v3.json_object(
        (ROOT / "projects/action/reports/a1/v2-cpu-smoke-receipt.json").read_text()
    )
    smoke = a1_v2.smoke_work()
    assert receipt["source"]["smoke_prompt_sha256"] == smoke["prompt_sha256"]
    assert receipt["source"]["call_manifest_sha256"] == v3.sha256(a1_v2.SEAL_PATH.read_bytes())
    assert receipt["visible_ids"] == v3.observation_ids(smoke["request"])
    arms = {(row["model"], row["decoder"]) for row in receipt["receipts"]}
    assert arms == {(m, d) for m in ("M0", "M1") for d in ("N", "C1")}
    for row in receipt["receipts"]:
        assert row["termination"] in a1_v2.TERMINATIONS
        assert set(row["cited_ids"] or []) <= set(receipt["visible_ids"])
    assert receipt["adapter_state_after"] is True
    assert receipt["prompt_tokens"]["items"] == 1780
    assert receipt["prompt_tokens"]["max"] <= receipt["prompt_tokens"]["bound"]
    assert receipt["d6_parity"]["rendered_prompt_digest_equal_res774"] == 96


def test_compute_estimate_is_derived_from_the_seal() -> None:
    from projects.action.evaluation import a1_analysis

    estimate = a1_analysis.v2_compute_estimate(1780, 702)
    assert estimate["expected_hours"] == pytest.approx((1780 * 7.87 + 1300) / 3600, abs=0.01)
    assert estimate["conservative_cu_ceiling_rate"] <= 11.0  # within the earlier 11 CU cap


def test_principal_error_analysis_rejects_changed_archive(tmp_path: Path) -> None:
    from projects.action.evaluation import a1_principal_errors

    changed = tmp_path / "changed.tar"
    changed.write_bytes(b"not accepted principal evidence")
    with pytest.raises(ValueError, match="archive differs"):
        a1_principal_errors.analyse(changed)


def test_principal_error_analysis_distinguishes_timing_and_claim_errors() -> None:
    from projects.action.evaluation import a1_principal_errors, a1_score

    case = a1_cases.load_manifest()["cases"][0]
    request = a1_v2.request_for("R-op", case)
    gold = a1_cases.gold_action(case)
    action = {
        **gold,
        "observation_ids": ["observation-1", "observation-2"],
        "target_claims": {**gold["target_claims"], "relationship": []},
    }
    row = a1_score.score_row(case=case, gold=gold, raw=v3.format_action(action), request=request)
    a1_principal_errors.classify(case, request, row, gold)
    assert row["operation_consistent"]
    assert row["observation_error"] == "SAME_MEASUREMENT_WRONG_DATE_SET"
    assert row["missing_latest"] and not row["missing_earliest"]
    assert row["wrong_claim_given_correct_analysis_operation"]
    assert not row["wrong_claim_given_correct_analysis_operation_support"]
