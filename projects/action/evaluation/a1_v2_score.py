"""A1 v2 frozen scoring specification and final scoring (RES-832).

The specification below is frozen in ``experiments/a1/analysis-plan-v2.json`` before any model
evaluation; ``load_plan`` refuses a plan that differs from this code. Scoring is a pure function
of committed chains, the sealed v2 manifest and the frozen gold.

Final-scoring verification (fail closed, per arm)
-------------------------------------------------
* every chain link, sequence number and frozen item order (``a1_chain.read_arm``);
* request and prompt digests against the seal, and the arm's model, decoder, representation,
  system and few-shot fields against the sealed condition;
* the frozen model identity (base revision and file digests, adapter step and digests, tokenizer,
  pinned runtime, precision and decoding settings) on every line;
* termination in the recorded set, the generation digest and the prompt token count.

An arm is ``COMPLETE`` only when every sealed item is committed and verified, ``PARTIAL`` when a
verified prefix exists, ``ABSENT`` otherwise. Contrasts and registered hypothesis decisions use
complete arms only, with exact frozen case coverage; a partial arm is described, never decided on.

Degenerate intervals
--------------------
A cluster bootstrap whose cluster differences are all equal has a zero-width interval. It is
flagged ``degenerate`` and judged from the exact cluster values. When both arms are constant at
0 or at 1 the contrast is ``FLOOR`` or ``CEILING``: it is never read as practical equivalence.
"""

from __future__ import annotations

import math
from pathlib import Path
from statistics import fmean
from typing import Any

from projects.action.contracts import a02_v3_contract as v3
from projects.action.evaluation import a1_score
from projects.action.operations import a1_chain, a1_v2

ROOT = Path(__file__).resolve().parents[3]
PLAN_SCHEMA = "DYNAMISLM_A1_ANALYSIS_PLAN_V2"
PRINCIPAL_ANALYSIS_SCHEMA = "DYNAMISLM_A1_PRINCIPAL_STAGE_ANALYSIS_V1"
MARGIN = a1_score.EQUIVALENCE_MARGIN  # 0.15, registered before v1
SUBSTANTIVE = a1_score.SUBSTANTIVE_EFFECT  # 0.20, registered before v1
INTENT_SENSITIVITY_FLOOR = 0.20
IDENTITY_KEYS = (
    "model",
    "adapter",
    "tokenizer",
    "runtime_packages",
    "precision",
    "attention",
    "greedy",
    "autocast",
    "tf32",
    "max_new_tokens",
    "eos_token_id",
)
FULL_METRICS = (
    "structured_valid",
    "exact",
    "acceptable",
    "semantic_acceptable",
    "analysis_class",
    "operation",
    "observation_set_exact",
    "observation_f1",
    "target_claims_exact",
)
# Each restricted probe is scored only on the fields its input can identify.
IDENTIFIABLE = {
    "D7-observations-only": ("structured_valid", "analysis_class"),
    "D7-question-only": ("structured_valid", "analysis_class", "target_claims_exact"),
    "D7-intent-swap": ("structured_valid", "follows_original_class", "follows_donor_class"),
}

HYPOTHESES: dict[str, Any] = {
    "H1": {
        "question": "Does the A0.2 field register, carrying the same information, help M1?",
        "primary": ["P-M1-R-hist-eq-C1", "P-M1-R-op-C1", "acceptable"],
        "robustness": ["D1-corrected-system-hist", "D1-corrected-system", "acceptable"],
        "rule": {
            "SUPPORTED": "primary LB > 0 and point >= 0.20 and robustness point > 0",
            "REJECTED_PRACTICAL_EQUIVALENCE": "primary CI inside (-0.15, 0.15), not FLOOR/CEILING",
            "DIRECTIONAL_NOT_SUBSTANTIVE": "primary LB > 0 otherwise",
            "NOT_IDENTIFIABLE_FLOOR_OR_CEILING": "both primary arms constant at 0 or at 1",
            "INCONCLUSIVE": "otherwise",
        },
        "secondary_not_decisive": {
            "semantic_assistance": ["D8-enriched-history", "P-M1-R-hist-eq-C1", "acceptable"],
            "untouched_model": ["P-M0-R-hist-eq-C1", "P-M0-R-op-C1", "acceptable"],
        },
        "excluded": "E-hist (stated measurement, comparability judgment) never decides H1",
    },
    "H2": {
        "question": "Does M1 rely on non-intent features (shortcut) rather than intent text?",
        "metric": "analysis_class, the only field every probe can identify",
        "full": "D7-M1-full",
        "observations_only": "D7-M1-observations-only",
        "swap": ["D7-M1-full", "D7-M1-intent-swap"],
        "m0_control": ["D7-M0-full", "D7-M0-intent-swap"],
        "text_reference": "D7-M1-question-only",
        "rule": {
            "NOT_IDENTIFIABLE_FULL_INPUT": "D7-M1-full class LB <= majority-class rate",
            "SUPPORTED_SHORTCUT": "sensitivity UB < 0.20 and observations-only excess LB > 0",
            "REJECTED_INTENT_SENSITIVE": "sensitivity LB >= 0.20 and excess UB < 0.15",
            "PARTIAL_SHORTCUT_SIGNAL": "exactly one SUPPORTED condition holds",
            "INCONCLUSIVE": "otherwise",
        },
        "definitions": {
            "intent_sensitivity": "paired over swap items: [full class = original] - "
            "[swap class = original]",
            "observations_only_excess": "observations-only class accuracy - majority-class rate",
        },
        "never_scored": "observation_ids or exact action on probes without observations",
    },
    "H5": {
        "question": "Does C1 fix structure without improving semantics?",
        "structural": ["P-M1-R-op-C1", "P-M1-R-op-N", "structured_valid"],
        "semantic": ["P-M1-R-op-C1", "P-M1-R-op-N", "semantic_acceptable"],
        "rule": {
            "NOT_SUPPORTED_NO_STRUCTURAL_GAIN": "structural LB <= 0 (degenerate: not every "
            "cluster improves)",
            "STRUCTURE_ONLY_SEMANTIC_FLOOR": "gain, both semantic arms constant at 0",
            "REJECTED_DECODER_IMPROVED_SEMANTICS": "gain and semantic LB > 0",
            "SUPPORTED_STRUCTURE_NOT_SEMANTICS": "gain and semantic CI inside (-0.15, 0.15) or "
            "semantic UB <= 0",
            "INCONCLUSIVE_SEMANTIC_EFFECT": "otherwise",
        },
        "secondary_not_decisive": {
            "untouched_model": ["P-M0-R-op-C1", "P-M0-R-op-N"],
            "historical_register": ["P-M1-R-hist-eq-C1", "P-M1-R-hist-eq-N"],
        },
        "semantic_definition": "strict acceptable, or the fixed gold-blind relaxed recovery "
        "equals an acceptable action; structure-independent by construction",
    },
}


class ScoringError(ValueError):
    pass


def plan() -> dict[str, Any]:
    sealed = a1_v2.load_manifest()
    return {
        "schema": PLAN_SCHEMA,
        "call_manifest_sha256": v3.sha256(a1_v2.SEAL_PATH.read_bytes()),
        "case_manifest_sha256": sealed["case_manifest_sha256"],
        "unit_of_inference": "scenario cluster; D7 clusters are A0.2 families (conservative)",
        "bootstrap": {"draws": a1_score.BOOTSTRAP_DRAWS, "seed": a1_score.BOOTSTRAP_SEED},
        "equivalence_margin": MARGIN,
        "substantive_effect": SUBSTANTIVE,
        "intent_sensitivity_floor": INTENT_SENSITIVITY_FLOOR,
        "probe_reference": sealed["probe_reference"],
        "full_metrics": list(FULL_METRICS),
        "identifiable_metrics": {key: list(value) for key, value in IDENTIFIABLE.items()},
        "verification": [
            "chain links, sequence and frozen item order",
            "request and prompt digests and condition fields",
            "frozen model identity on every line",
            "termination in " + ", ".join(a1_v2.TERMINATIONS),
            "generation digest and prompt token count",
        ],
        "arm_status": ["COMPLETE", "PARTIAL", "ABSENT"],
        "decisions_require": "COMPLETE arms with exact frozen case coverage",
        "degenerate_interval": "zero-width bootstrap judged from exact cluster values; "
        "FLOOR/CEILING never read as equivalence",
        "hypotheses": HYPOTHESES,
    }


def load_plan() -> dict[str, Any]:
    data = a1_v2.PLAN_PATH.read_bytes()
    recorded = v3.json_object(data.decode("utf-8"))
    if data != (v3.canonical(recorded) + "\n").encode() or recorded != plan():
        raise ScoringError("A1 v2 analysis plan differs from the frozen specification")
    return recorded


# --------------------------------------------------------------------------- verification


def expected_identity(device: str = "cuda") -> dict[str, Any]:
    from projects.action.operations import a1_backend

    full = a1_backend.identity(device)
    return {key: full[key] for key in IDENTITY_KEYS} | {
        "model": {key: full["model"][key] for key in ("id", "revision", "files")},
        "adapter": {key: full["adapter"][key] for key in ("step", "files")},
    }


def _identity_view(identity: dict[str, Any]) -> dict[str, Any]:
    view = {key: identity.get(key) for key in IDENTITY_KEYS}
    view["model"] = {
        key: (identity.get("model") or {}).get(key) for key in ("id", "revision", "files")
    }
    view["adapter"] = {key: (identity.get("adapter") or {}).get(key) for key in ("step", "files")}
    return view


def _load_pinned_tokenizer(identity: dict[str, Any]) -> Any:
    from importlib.metadata import PackageNotFoundError, version

    from projects.action.operations import a02_v3_preflight

    files = (identity.get("tokenizer") or {}).get("files")
    packages = identity.get("runtime_packages")
    if not isinstance(files, dict) or not files:
        raise ScoringError("frozen tokenizer file digests are absent")
    if not isinstance(packages, dict):
        raise ScoringError("frozen tokenizer runtime identity is absent")
    try:
        if files != v3.load_profile()["tokenizer"]["files"]:
            raise ScoringError(
                "generation identity tokenizer digests differ from the pinned profile"
            )
        if any(version(name) != packages.get(name) for name in ("transformers", "tokenizers")):
            raise ScoringError(
                "local tokenizer runtime differs from the frozen generation identity"
            )
        tokenizer = a02_v3_preflight.load_pinned_tokenizer()
    except (OSError, ValueError, PackageNotFoundError) as exc:
        raise ScoringError("cannot load the hash-verified pinned tokenizer") from exc
    return tokenizer


def _token_ids(value: Any, label: str, upper: int | None = None) -> list[int]:
    if not isinstance(value, list) or not value or any(type(item) is not int for item in value):
        raise ScoringError(f"{label} must be a nonempty vector of integer token ids")
    if any(item < 0 or (upper is not None and item >= upper) for item in value):
        raise ScoringError(f"{label} contains an out-of-range token id")
    return value


def _verify_prompt_tokens(
    condition: dict[str, Any],
    item: dict[str, Any],
    entry: dict[str, Any],
    identity: dict[str, Any],
    tokenizer: Any,
) -> None:
    case = a1_v2.case_for(condition, item["case_id"])
    request = a1_v2.request_for(condition["representation"], case)
    messages = a1_v2.render_messages(request, condition["system"], condition["fewshot"])
    from types import SimpleNamespace

    from projects.action.operations import a1_run

    try:
        prompt_ids, rendered = a1_run.prompt_ids(SimpleNamespace(tokenizer=tokenizer), messages)
    except (TypeError, ValueError) as exc:
        raise ScoringError(f"{condition['arm']}: pinned tokenizer cannot reproduce prompt") from exc
    recorded = _token_ids(entry.get("prompt_token_ids"), "prompt_token_ids", len(tokenizer))
    from projects.action.operations.a1_backend import MAX_PROMPT_TOKENS

    maximum = identity.get("max_prompt_tokens", MAX_PROMPT_TOKENS)
    if type(maximum) is not int or len(recorded) > maximum:
        raise ScoringError(f"{condition['arm']}: prompt exceeds the frozen token limit")
    if (
        recorded != prompt_ids
        or entry.get("prompt_tokens") != len(prompt_ids)
        or entry.get("rendered_prompt_sha256") != v3.sha256(rendered.encode())
    ):
        raise ScoringError(f"{condition['arm']}: prompt token vector differs from the seal")


def _verify_generation(entry: dict[str, Any], identity: dict[str, Any], tokenizer: Any) -> None:
    maximum = identity.get("max_new_tokens")
    eos = identity.get("eos_token_id")
    if type(maximum) is not int or maximum <= 0 or type(eos) is not int:
        raise ScoringError("frozen generation bounds or EOS id are invalid")
    try:
        vocab_size = len(tokenizer)
    except (TypeError, AttributeError) as exc:
        raise ScoringError("pinned tokenizer has no vocabulary size") from exc
    ids = _token_ids(entry.get("token_ids"), "token_ids", vocab_size)
    if len(ids) > maximum:
        raise ScoringError("generation exceeds the frozen token limit")
    has_eos = eos in ids
    if eos in ids[:-1]:
        raise ScoringError("EOS may appear only as the final generated token")
    termination = entry.get("termination")
    if termination == "MODEL_EOS":
        valid_termination = ids[-1] == eos
    elif termination == "TOKEN_LIMIT":
        valid_termination = len(ids) == maximum and not has_eos
    else:
        valid_termination = False
    if not valid_termination:
        raise ScoringError("termination does not match the actual token vector")
    if entry.get("generation_sha256") != v3.sha256(v3.canonical(ids).encode()):
        raise ScoringError("generation digest differs from the actual token vector")
    try:
        decoded = tokenizer.decode(ids, skip_special_tokens=True)
    except (TypeError, ValueError) as exc:
        raise ScoringError("pinned tokenizer cannot decode generation") from exc
    if not isinstance(entry.get("raw_output"), str) or decoded != entry["raw_output"]:
        raise ScoringError("raw output differs from pinned-tokenizer decoding")


def verify_arm(
    condition: dict[str, Any],
    root: Path,
    identity: dict[str, Any],
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Verified committed entries of one sealed arm and its COMPLETE/PARTIAL/ABSENT status."""
    arm = condition["arm"]
    expected = [
        {"case_id": item["item_id"], "prompt_sha256": item["prompt_sha256"]}
        for item in condition["items"]
    ]
    state = a1_chain.read_arm(a1_chain.arm_path(arm, root), arm, expected)
    if state["torn_tail_discarded"]:
        raise ScoringError(f"{arm}: torn tail must be repaired by the runner before scoring")
    tokenizer = tokenizer if tokenizer is not None else _load_pinned_tokenizer(identity)
    for seq, entry in enumerate(state["entries"]):
        item = condition["items"][seq]
        for field in ("role", "model", "decoder", "representation", "system", "fewshot"):
            if entry.get(field) != condition[field]:
                raise ScoringError(f"{arm} line {seq}: {field} differs from the seal")
        if entry.get("request_sha256") != item["request_sha256"]:
            raise ScoringError(f"{arm} line {seq}: request digest differs from the seal")
        _verify_generation(entry, identity, tokenizer)
        _verify_prompt_tokens(condition, condition["items"][seq], entry, identity, tokenizer)
        if _identity_view(entry.get("identity") or {}) != identity:
            raise ScoringError(f"{arm} line {seq}: model identity differs from the frozen one")
    committed = len(state["entries"])
    status = "COMPLETE" if committed == len(expected) else ("PARTIAL" if committed else "ABSENT")
    return {
        "arm": arm,
        "status": status,
        "committed": committed,
        "planned": len(expected),
        "entries": state["entries"],
    }


# --------------------------------------------------------------------------- rows


def score_entries(condition: dict[str, Any], entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for seq, entry in enumerate(entries):
        item = condition["items"][seq]
        case = a1_v2.case_for(condition, item["case_id"])
        request = a1_v2.request_for(condition["representation"], case)
        if a1_v2.request_sha256(request) != item["request_sha256"]:
            raise ScoringError(f"{condition['arm']}: local request differs from the seal")
        gold = case["gold"] if "gold" in case else _cohort_gold(case)
        acceptable = list(case.get("acceptable_actions") or [gold])
        row = a1_score.score_row(
            case=case, gold=gold, raw=entry["raw_output"], request=request, acceptable=acceptable
        )
        relaxed = row["relaxed_action"]
        row["semantic_acceptable"] = int(
            bool(row["acceptable"]) or (relaxed is not None and relaxed in acceptable)
        )
        recovered = row["action"] or _unique_complete_action(entry["raw_output"], request)
        row["prospective_semantic_acceptable"] = int(
            recovered is not None and recovered in acceptable
        )
        predicted = (row["action"] or {}).get("analysis_class")
        row["follows_original_class"] = int(predicted == gold["analysis_class"])
        donor = case.get("donor")
        row["follows_donor_class"] = int(donor is not None and predicted == donor["analysis_class"])
        row["termination"] = entry["termination"]
        rows.append(row)
    return rows


def _unique_complete_action(raw: str, request: dict[str, Any]) -> dict[str, Any] | None:
    """Recover one complete action object; never repair values or choose between candidates."""
    try:
        value = v3.json_object(raw)
    except (TypeError, ValueError):
        return None
    if set(value) == set(v3.ACTION_FIELDS):
        action = value
    elif set(value) == {"name", "arguments"} and value.get("name") == v3.TOOL_NAME:
        action = value["arguments"]
        if not isinstance(action, dict) or set(action) != set(v3.ACTION_FIELDS):
            return None
    else:
        return None
    try:
        v3.validate_arguments(action, v3.observation_ids(request))
    except (TypeError, ValueError):
        return None
    return v3.normalize_action(action)


def _cohort_gold(case: dict[str, Any]) -> dict[str, Any]:
    from projects.action.operations import a1_cases

    return a1_cases.gold_action(case)


# --------------------------------------------------------------------------- statistics


def _constant(rows: list[dict[str, Any]], key: str) -> float | None:
    values = {float(row[key]) for row in rows}
    return values.pop() if len(values) == 1 else None


def contrast(
    left: dict[str, Any] | None, right: dict[str, Any] | None, key: str
) -> dict[str, Any] | None:
    """Paired cluster contrast between two COMPLETE arms with identical case coverage."""
    if (
        left is None
        or right is None
        or left["status"] != "COMPLETE"
        or right["status"] != "COMPLETE"
    ):
        return None
    lrows = {row["case_id"]: row for row in left["rows"]}
    rrows = {row["case_id"]: row for row in right["rows"]}
    left_ids, right_ids = set(lrows), set(rrows)
    exact = left_ids == right_ids
    documented_h2_subset = (
        left.get("arm") in ("D7-M1-full", "D7-M0-full")
        and right.get("arm") == left["arm"].replace("-full", "-intent-swap")
        and right_ids < left_ids
    )
    if not exact and not documented_h2_subset:
        return None
    common = sorted(right_ids if documented_h2_subset else left_ids)
    if not common or any(lrows[case]["cluster"] != rrows[case]["cluster"] for case in common):
        return None
    lsel = [lrows[case] for case in common]
    rsel = [rrows[case] for case in common]
    result = a1_score.paired_bootstrap(lsel, rsel, key)
    diffs: dict[str, list[float]] = {}
    for case in common:
        diffs.setdefault(lrows[case]["cluster"], []).append(
            float(lrows[case][key]) - float(rrows[case][key])
        )
    cluster_diffs = [fmean(values) for values in diffs.values()]
    result["degenerate"] = len(set(cluster_diffs)) == 1
    result["all_clusters_improve"] = all(value > 0 for value in cluster_diffs)
    lc, rc = _constant(lsel, key), _constant(rsel, key)
    if lc is not None and lc == rc and lc in (0.0, 1.0):
        result["verdict"] = "FLOOR" if lc == 0.0 else "CEILING"
    result.update(
        left=left["arm"],
        right=right["arm"],
        metric=key,
        coverage=len(common),
        coverage_basis="DOCUMENTED_D7_SWAP_SUBSET" if documented_h2_subset else "EXACT_INVENTORY",
    )
    return result


def proportion(arm: dict[str, Any] | None, key: str) -> dict[str, Any] | None:
    if arm is None or arm["status"] != "COMPLETE":
        return None
    return a1_score.cluster_bootstrap(arm["rows"], key)


# --------------------------------------------------------------------------- hypotheses


def _complete(arms: dict[str, Any], names: list[str]) -> bool:
    return all(arms.get(name, {}).get("status") == "COMPLETE" for name in names)


def decide_h1(arms: dict[str, Any]) -> dict[str, Any]:
    spec = HYPOTHESES["H1"]
    names = spec["primary"][:2] + spec["robustness"][:2]
    if not _complete(arms, names):
        return {"status": "NOT_EVALUABLE", "reason": "required arms are not COMPLETE"}
    primary = contrast(arms[names[0]], arms[names[1]], "acceptable")
    robust = contrast(arms[names[2]], arms[names[3]], "acceptable")
    assert primary is not None and robust is not None
    low, high = primary["ci95"]
    if primary["verdict"] in ("FLOOR", "CEILING"):
        status = "NOT_IDENTIFIABLE_FLOOR_OR_CEILING"
    elif low > 0 and primary["estimate"] >= SUBSTANTIVE and robust["estimate"] > 0:
        status = "SUPPORTED"
    elif low > -MARGIN and high < MARGIN:
        status = "REJECTED_PRACTICAL_EQUIVALENCE"
    elif low > 0:
        status = "DIRECTIONAL_NOT_SUBSTANTIVE"
    else:
        status = "INCONCLUSIVE"
    secondary = {
        name: contrast(arms.get(pair[0]), arms.get(pair[1]), pair[2])
        for name, pair in spec["secondary_not_decisive"].items()
    }
    return {"status": status, "primary": primary, "robustness": robust, "secondary": secondary}


def decide_h5(arms: dict[str, Any]) -> dict[str, Any]:
    spec = HYPOTHESES["H5"]
    if not _complete(arms, spec["structural"][:2]):
        return {"status": "NOT_EVALUABLE", "reason": "required arms are not COMPLETE"}
    structural = contrast(
        arms[spec["structural"][0]], arms[spec["structural"][1]], "structured_valid"
    )
    semantic = contrast(arms[spec["semantic"][0]], arms[spec["semantic"][1]], "semantic_acceptable")
    assert structural is not None and semantic is not None
    gain = (
        structural["all_clusters_improve"]
        if structural["degenerate"]
        else structural["ci95"][0] > 0
    )
    low, high = semantic["ci95"]
    if not gain:
        status = "NOT_SUPPORTED_NO_STRUCTURAL_GAIN"
    elif semantic["verdict"] == "FLOOR":
        status = "STRUCTURE_ONLY_SEMANTIC_FLOOR"
    elif low > 0:
        status = "REJECTED_DECODER_IMPROVED_SEMANTICS"
    elif (low > -MARGIN and high < MARGIN) or high <= 0:
        status = "SUPPORTED_STRUCTURE_NOT_SEMANTICS"
    else:
        status = "INCONCLUSIVE_SEMANTIC_EFFECT"
    secondary = {}
    for name, (c1, native) in spec["secondary_not_decisive"].items():
        secondary[name] = {
            "structural": contrast(arms.get(c1), arms.get(native), "structured_valid"),
            "semantic": contrast(arms.get(c1), arms.get(native), "semantic_acceptable"),
        }
    return {
        "status": status,
        "structural": structural,
        "semantic": semantic,
        "secondary": secondary,
    }


def _shifted(estimate: dict[str, Any], offset: float) -> dict[str, Any]:
    return {
        "estimate": estimate["estimate"] - offset,
        "ci95": [estimate["ci95"][0] - offset, estimate["ci95"][1] - offset],
        "reference": offset,
    }


def decide_h2(arms: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    spec = HYPOTHESES["H2"]
    names = [spec["full"], spec["observations_only"], *spec["swap"]]
    if not _complete(arms, names):
        return {"status": "NOT_EVALUABLE", "reason": "required arms are not COMPLETE"}
    majority = reference["majority_class_rate"]
    full = proportion(arms[spec["full"]], "analysis_class")
    excess_raw = proportion(arms[spec["observations_only"]], "analysis_class")
    sensitivity = contrast(arms[spec["swap"][0]], arms[spec["swap"][1]], "follows_original_class")
    assert full is not None and excess_raw is not None and sensitivity is not None
    excess = _shifted(excess_raw, majority)
    m0 = contrast(
        arms.get(spec["m0_control"][0]), arms.get(spec["m0_control"][1]), "follows_original_class"
    )
    insensitive = sensitivity["ci95"][1] < INTENT_SENSITIVITY_FLOOR
    structural_signal = excess["ci95"][0] > 0
    if full["ci95"][0] <= majority:
        status = "NOT_IDENTIFIABLE_FULL_INPUT"
    elif insensitive and structural_signal:
        status = "SUPPORTED_SHORTCUT"
    elif sensitivity["ci95"][0] >= INTENT_SENSITIVITY_FLOOR and excess["ci95"][1] < MARGIN:
        status = "REJECTED_INTENT_SENSITIVE"
    elif insensitive or structural_signal:
        status = "PARTIAL_SHORTCUT_SIGNAL"
    else:
        status = "INCONCLUSIVE"
    return {
        "status": status,
        "full_class": full,
        "observations_only_excess": excess,
        "intent_sensitivity": sensitivity,
        "m0_intent_sensitivity": m0,
        "question_only_class": proportion(arms.get(spec["text_reference"]), "analysis_class"),
    }


# --------------------------------------------------------------------------- analysis


def analyse(
    root: Path, identity: dict[str, Any] | None = None, tokenizer: Any | None = None
) -> dict[str, Any]:
    sealed = a1_v2.load_manifest()
    frozen = load_plan()
    ident = identity if identity is not None else expected_identity()
    tok = tokenizer if tokenizer is not None else _load_pinned_tokenizer(ident)
    arms: dict[str, Any] = {}
    for condition in a1_v2.all_conditions(sealed):
        verified = verify_arm(condition, root, ident, tok)
        verified["rows"] = score_entries(condition, verified.pop("entries"))
        arms[condition["arm"]] = verified
    summaries = {}
    for name, arm in arms.items():
        metrics = IDENTIFIABLE.get(sealed_representation(sealed, name), FULL_METRICS)
        summaries[name] = {
            "status": arm["status"],
            "committed": arm["committed"],
            "planned": arm["planned"],
            "metrics": {
                key: a1_score.cluster_bootstrap(arm["rows"], key) if arm["rows"] else None
                for key in metrics
            },
            "decision_eligible": arm["status"] == "COMPLETE",
        }
    return {
        "schema": "DYNAMISLM_A1_ANALYSIS_V2",
        "plan_sha256": v3.sha256(a1_v2.PLAN_PATH.read_bytes()),
        "planned_generations": sealed["total_planned_generations"],
        "committed_generations": sum(arm["committed"] for arm in arms.values()),
        "arms": summaries,
        "hypotheses": {
            "H1": decide_h1(arms),
            "H2": decide_h2(arms, frozen["probe_reference"]),
            "H5": decide_h5(arms),
        },
    }


def _load_principal_stage(path: Path) -> tuple[dict[str, Any], str]:
    try:
        return a1_v2.load_principal_stage(path)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ScoringError("principal-stage manifest differs from its frozen inputs") from exc


def _factorial_effects(
    arms: dict[str, dict[str, Any]], endpoints: list[str], directions: dict[str, Any]
) -> dict[str, Any]:
    factor_values = {
        "adaptation": {"M1": 1, "M0": -1},
        "representation": {"R-hist-eq": 1, "R-op": -1},
        "decoder": {"C1": 1, "N": -1},
    }
    if directions != {
        "adaptation": "M1 minus M0",
        "representation": "R-hist-eq minus R-op",
        "decoder": "C1 minus N",
    }:
        raise ScoringError("principal-stage factorial directions differ")
    factor_order = tuple(factor_values)
    terms = {
        "adaptation": ("adaptation",),
        "representation": ("representation",),
        "decoder": ("decoder",),
        "adaptation_x_representation": ("adaptation", "representation"),
        "adaptation_x_decoder": ("adaptation", "decoder"),
        "representation_x_decoder": ("representation", "decoder"),
        "adaptation_x_representation_x_decoder": factor_order,
    }
    denominators = {1: 4.0, 2: 2.0, 3: 1.0}
    expected_cells = {
        (model, representation, decoder)
        for model in factor_values["adaptation"]
        for representation in factor_values["representation"]
        for decoder in factor_values["decoder"]
    }
    observed_cells = {
        (arm.get("model"), arm.get("representation"), arm.get("decoder")) for arm in arms.values()
    }
    if len(arms) != 8 or observed_cells != expected_cells:
        raise ScoringError("principal effects require the exact eight factorial cells")
    lookup: dict[str, dict[str, dict[str, Any]]] = {}
    expected_ids: set[str] | None = None
    cluster_by_case: dict[str, str] = {}
    for arm_name, arm in arms.items():
        rows = arm["rows"]
        by_id = {row["case_id"]: row for row in rows}
        ids = set(by_id)
        if len(ids) != len(rows) or (expected_ids is not None and ids != expected_ids):
            raise ScoringError("principal arms do not have exact paired case inventories")
        expected_ids = ids
        for case_id, row in by_id.items():
            cluster = row["cluster"]
            if case_id in cluster_by_case and cluster_by_case[case_id] != cluster:
                raise ScoringError("principal case cluster assignment differs across arms")
            cluster_by_case[case_id] = cluster
        lookup[arm_name] = by_id
    if expected_ids is None or len(expected_ids) != 48 or len(set(cluster_by_case.values())) != 24:
        raise ScoringError("principal stage requires 48 paired cases in 24 clusters")

    result: dict[str, Any] = {}
    for endpoint in endpoints:
        metric = (
            "prospective_semantic_acceptable" if endpoint == "semantic_acceptable" else endpoint
        )
        result[endpoint] = {}
        for name, factors in terms.items():
            factor_keys = {
                "adaptation": "model",
                "representation": "representation",
                "decoder": "decoder",
            }
            weights = {
                arm_name: math.prod(
                    factor_values[factor][arms[arm_name][factor_keys[factor]]] for factor in factors
                )
                / denominators[len(factors)]
                for arm_name in arms
            }
            case_effects: dict[str, float] = {}
            for case_id in sorted(expected_ids):
                weighted = 0.0
                for arm_name, row_by_id in lookup.items():
                    observed = row_by_id[case_id][metric]
                    if type(observed) not in (int, float) or not math.isfinite(float(observed)):
                        raise ScoringError(f"{endpoint}: invalid value in principal rows")
                    weighted += weights[arm_name] * float(observed)
                case_effects[case_id] = weighted
            effect_rows = [
                {"cluster": cluster_by_case[case_id], "effect": value}
                for case_id, value in case_effects.items()
            ]
            estimate = a1_score.cluster_bootstrap(effect_rows, "effect")
            result[endpoint][name] = {
                "estimate": estimate["estimate"],
                "ci95": estimate["ci95"],
                "clusters": estimate["clusters"],
                "items": len(expected_ids),
                "basis": "PAIRED_CASE_EFFECTS_EQUAL_CLUSTER_BOOTSTRAP",
            }
    return result


def _prospective_h5(arms: dict[str, dict[str, Any]], spec: dict[str, Any]) -> dict[str, Any]:
    c1_name, native_name = spec["pair"]
    structural = contrast(arms[c1_name], arms[native_name], "structured_valid")
    semantic = contrast(arms[c1_name], arms[native_name], "prospective_semantic_acceptable")
    if structural is None or semantic is None:
        return {"status": "NOT_EVALUABLE"}
    structural_gain = (
        structural["all_clusters_improve"]
        if structural["degenerate"]
        else structural["ci95"][0] > 0
    )
    low, high = semantic["ci95"]
    left, right = arms[c1_name]["rows"], arms[native_name]["rows"]
    shared_endpoint = _constant(left, "prospective_semantic_acceptable")
    shared_control = _constant(right, "prospective_semantic_acceptable")
    floor_ceiling = shared_endpoint == shared_control and shared_endpoint in (0.0, 1.0)
    degenerate_zero = semantic["degenerate"] and low == high == 0.0
    equivalent = (
        not floor_ceiling
        and not degenerate_zero
        and low > -float(spec["equivalence_margin"])
        and high < float(spec["equivalence_margin"])
    )
    direction = "POSITIVE" if low > 0 else ("NONPOSITIVE" if high <= 0 else "UNCERTAIN")
    if not structural_gain:
        status = "NOT_SUPPORTED_NO_STRUCTURAL_GAIN"
    elif floor_ceiling:
        status = (
            "STRUCTURE_ONLY_SEMANTIC_FLOOR"
            if shared_endpoint == 0.0
            else "STRUCTURE_ONLY_SEMANTIC_CEILING"
        )
    elif degenerate_zero:
        status = "DEGENERATE_ZERO_INTERVAL_NOT_EQUIVALENCE"
    elif equivalent:
        status = "PRACTICAL_EQUIVALENCE"
    elif direction == "POSITIVE":
        status = "SEMANTIC_IMPROVEMENT"
    elif direction == "NONPOSITIVE":
        status = "NONPOSITIVE_NOT_EQUIVALENT"
    else:
        status = "INCONCLUSIVE_SEMANTIC_EFFECT"
    return {
        "status": status,
        "structural_gain": structural_gain,
        "structural": structural,
        "semantic": semantic,
        "semantic_direction": direction,
        "practical_equivalence": "EQUIVALENT" if equivalent else "NOT_ESTABLISHED",
        "equivalence_reason": (
            "SHARED_FLOOR_OR_CEILING"
            if floor_ceiling
            else "DEGENERATE_ZERO_INTERVAL"
            if degenerate_zero
            else "CI_WITHIN_MARGIN"
            if equivalent
            else "CI_NOT_WITHIN_MARGIN"
        ),
    }


def analyse_principal_stage(
    root: Path,
    identity: dict[str, Any] | None = None,
    tokenizer: Any | None = None,
    stage_path: Path = a1_v2.PRINCIPAL_STAGE_PATH,
) -> dict[str, Any]:
    """Analyze the prospective principal-only stage without deciding H1 or H2."""
    stage, stage_sha256 = _load_principal_stage(stage_path)
    factorial = stage["analysis"]["factorial"]
    h5 = stage["analysis"]["H5"]
    if (
        factorial["endpoints"] != ["acceptable", "structured_valid", "semantic_acceptable"]
        or h5["pair"] != HYPOTHESES["H5"]["structural"][:2]
        or h5["equivalence_margin"] != MARGIN
    ):
        raise ScoringError("principal-stage scoring fields differ from the reviewed amendment")
    sealed = a1_v2.load_manifest()
    conditions = {
        condition["arm"]: condition
        for condition in a1_v2.all_conditions(sealed)
        if condition["role"] == "PRINCIPAL_FACTORIAL"
    }
    ident = identity if identity is not None else expected_identity()
    tok = tokenizer if tokenizer is not None else _load_pinned_tokenizer(ident)
    arms = {}
    for name in stage["expected_arms"]:
        condition = conditions[name]
        verified = verify_arm(condition, root, ident, tok)
        verified["rows"] = score_entries(conditions[name], verified.pop("entries"))
        verified.update(
            model=condition["model"],
            representation=condition["representation"],
            decoder=condition["decoder"],
        )
        arms[name] = verified
    ready = all(arm["status"] == "COMPLETE" for arm in arms.values())
    result: dict[str, Any] = {
        "schema": PRINCIPAL_ANALYSIS_SCHEMA,
        "stage_sha256": stage_sha256,
        "status": "COMPLETE" if ready else "NOT_EVALUABLE",
        "calls_expected": stage["calls"],
        "calls_committed": sum(arm["committed"] for arm in arms.values()),
        "arms": {
            name: {
                "status": arm["status"],
                "committed": arm["committed"],
                "planned": arm["planned"],
            }
            for name, arm in arms.items()
        },
        "hypotheses": {
            "H1": {"status": "AWAITING_DIAGNOSTICS", "reason": stage["analysis"]["H1"]},
            "H2": {
                "status": "NOT_EVALUABLE_APPLICABILITY",
                "reason": stage["analysis"]["H2"],
            },
        },
    }
    if not ready:
        result["factorial"] = None
        result["hypotheses"]["H5"] = {"status": "NOT_EVALUABLE"}
        return result
    result["factorial"] = _factorial_effects(arms, factorial["endpoints"], factorial["direction"])
    result["hypotheses"]["H5"] = _prospective_h5(arms, h5)
    return result


def sealed_representation(sealed: dict[str, Any], arm: str) -> str:
    for condition in a1_v2.all_conditions(sealed):
        if condition["arm"] == arm:
            return str(condition["representation"])
    raise ScoringError(f"unknown v2 arm: {arm}")


def main() -> None:
    value = plan()
    a1_v2.PLAN_PATH.write_text(v3.canonical(value) + "\n", encoding="utf-8")
    print(f"A1_V2_PLAN_SHA256={v3.sha256(a1_v2.PLAN_PATH.read_bytes())}")


if __name__ == "__main__":
    main()
