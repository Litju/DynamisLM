"""A1 v2: the prospective amendment of the frozen A1 design (RES-832).

v1 is preserved byte-for-byte (``a1_representation``, ``a1_manifest``, ``call-manifest-v1.json``
and every execution record). v1 is not valid for inference: its renderer serialised the raw
request, so no sealed prompt showed the model the ``observation-N`` identifiers that the system
prompt, the C1 grammar and the scorer all require. v2 corrects that and the three
identifiability defects found by the independent audit. It is frozen before any model call.

Amendments
----------
1. **Visible identifiers.** Every target request is rendered through the canonical V3 renderer
   ``a02_v3_contract.user_message``, which is what A0.2 training, the deployed path and RES-774
   used. ``visible_ids`` proves that the identifiers shown equal, in order, the identifiers the C1
   grammar and the scorer accept.
2. **H1 separation.** v1 ``R-hist`` carried the authored ``stated_measurement`` and a precomputed
   comparability judgment that ``R-op`` lacks, so it measured a package. v2 ``R-hist-eq`` keeps
   the A0.2 field register but only content that is a pure function of ``R-op``, and
   ``recover_operational`` proves the mapping is invertible on every frozen case. The enriched v1
   content survives as the separate assistance arm ``E-hist`` (D8).
3. **H2 identifiability.** v1 scored observation binding on probes that had no observations, so
   H2 could never fire. v2 adds matched full-input controls on both models, scores each restricted
   probe only on the fields its input can identify, and adds an intent-swap counterfactual on both
   models.
4. **D6 parity.** D6 renders ``BoundRequest.model_request()`` exactly as RES-774 did; the rendered
   prompt digest is compared with every historical RES-774 receipt where the evidence exists.

The 48-case cohort, its gold and its clusters are reused unchanged (``cases-v1.json``).
"""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
from typing import Any

from projects.action.contracts import a02_v3_contract as v3
from projects.action.operations import a1_cases
from projects.action.operations import a1_representation as rep

ROOT = Path(__file__).resolve().parents[3]
CONDITION_SCHEMA = "DYNAMISLM_A1_CALL_MANIFEST_V2"
SEAL_SCHEMA = "DYNAMISLM_A1_CALL_SEAL_V2"
SEAL_PATH = ROOT / "projects/action/experiments/a1/call-manifest-v2.json"
PLAN_PATH = ROOT / "projects/action/experiments/a1/analysis-plan-v2.json"
SMOKE_PATH = ROOT / "projects/action/experiments/a1/smoke-input-v1.json"
PRINCIPAL_STAGE_PATH = ROOT / "projects/action/experiments/a1/principal-stage-v1.json"
V1_SEAL_SHA256 = "9e76dfe93c8a3e3c132379fd053fdd1a5c0d5f624f83c94c0b7931f5674ea435"

MODELS = {"M0": "untouched SmolLM3-3B", "M1": "historical step-510 LoRA"}
DECODERS = {"N": "native greedy", "C1": "token-level V3 grammar mask"}
FEWSHOT = {"0": "zero-shot", "3": "three A0.2 TRAIN exemplars"}
REPRESENTATION_LABEL = {
    "R-op": "operational BoundRequest.model_request(), canonical V3 visible ids",
    "R-hist-eq": "A0.2 field register carrying only R-op information (proven invertible)",
    "E-hist": "v1 R-hist content: R-hist-eq plus stated measurement and comparability judgment",
    "E-op": "R-op plus a fixed gold-blind objective field",
    "D3-constant-claims": "R-op with one constant non-gold requested_claims request",
    "D4-human": "R-op with human labels instead of registry stable ids",
    "D6-retrospective": "RES-774 BoundRequest.model_request(), RES-774 prompt path",
    "D7-full": "A0.2 HELDOUT request, unrestricted",
    "D7-observations-only": "A0.2 HELDOUT observation rows only",
    "D7-question-only": "A0.2 HELDOUT question and objective text only",
    "D7-intent-swap": "A0.2 HELDOUT request with intent text from another family",
}
FAMILY_FREE_PROTOCOL = "Fictional fixed protocol"
TERMINATIONS = ("MODEL_EOS", "TOKEN_LIMIT")


class DesignError(ValueError):
    pass


# --------------------------------------------------------------------------- rendering


def render_messages(
    request: dict[str, Any], system: str, fewshot: str = "0"
) -> list[dict[str, str]]:
    """Exact chat messages. The user turn is ``v3.user_message``: ids are always visible."""
    messages = [{"role": "system", "content": rep.system_prompt(system)}]
    if fewshot == "3":
        for exemplar in rep.fewshot_exemplars():
            # Exemplars are already ``v3.visible_request`` values from the A0.2 TRAIN split.
            messages.append(
                {"role": "user", "content": v3.canonical({v3.REQUEST_KEY: exemplar["request"]})}
            )
            messages.append({"role": "assistant", "content": exemplar["action"]})
    elif fewshot != "0":
        raise DesignError(f"unknown few-shot arm: {fewshot}")
    messages.append({"role": "user", "content": v3.user_message(request)})
    return messages


def visible_ids(request: dict[str, Any], messages: list[dict[str, str]]) -> list[str]:
    """The ids the target turn shows; refuses any mismatch with what C1 and the scorer accept."""
    shown = v3.json_object(messages[-1]["content"])[v3.REQUEST_KEY]["observations"]
    ids = [row.get("id") for row in shown]
    accepted = v3.observation_ids(request)
    if ids != accepted:
        raise DesignError(f"visible ids {ids} differ from accepted ids {accepted}")
    return ids


def prompt_sha256(messages: list[dict[str, str]]) -> str:
    return v3.sha256(v3.canonical(messages).encode())


def request_sha256(request: dict[str, Any]) -> str:
    return v3.sha256(v3.canonical(request).encode())


# --------------------------------------------------------------------------- H1 representations


@functools.lru_cache(maxsize=1)
def _label_inverse() -> dict[str, dict[str, str]]:
    """Human label -> stable id, built from the frozen cohort and refused unless one-to-one."""
    maps: dict[str, dict[str, set[str]]] = {"measurement": {}, "protocol": {}, "device": {}}
    tables = {
        "measurement": rep.METRIC_LABEL,
        "protocol": rep.PROTOCOL_LABEL,
        "device": rep.DEVICE_LABEL,
    }
    for case in a1_cases.load_manifest()["cases"]:
        for row in rep.operational_request(case)["observations"]:
            for field, table in tables.items():
                label = table[rep._metric_key(row[field])]
                maps[field].setdefault(label, set()).add(row[field])
    inverse: dict[str, dict[str, str]] = {}
    for field, labels in maps.items():
        for label, ids in labels.items():
            if len(ids) != 1:
                raise DesignError(f"{field} label {label!r} is not one-to-one: {sorted(ids)}")
        inverse[field] = {label: next(iter(ids)) for label, ids in labels.items()}
    return inverse


def equivalent_historical_request(case: dict[str, Any]) -> dict[str, Any]:
    """``R-hist-eq``: the A0.2 register as a pure, invertible function of ``R-op``.

    Kept from A0.2: ``objective`` (the question verbatim), ``question``, ``measurement``, human
    labelled observation rows with ``role`` and ``processing_method``, and the case-constant
    evidence, context, protocol and documentation strings. ``measurement`` lists the distinct row
    labels in row order, so it never carries the authored ``stated_measurement``.
    ``comparability_evidence`` is omitted: it is a precomputed judgment, i.e. assistance, and it
    lives in ``E-hist`` only. ``role`` is the row position (baseline, follow-up n).
    """
    request = rep.operational_request(case)
    if request.get("requested_claims") != {"measurement": [], "relationship": []}:
        raise DesignError(f"{case['case_id']}: R-op claims are not the deployed empty request")
    rows = []
    for index, row in enumerate(request["observations"]):
        rows.append(
            {
                "measurement": rep.METRIC_LABEL[rep._metric_key(row["measurement"])],
                "protocol": rep.PROTOCOL_LABEL[rep._metric_key(row["protocol"])],
                "device": rep.DEVICE_LABEL[rep._metric_key(row["device"])],
                "processing_method": "repository synthetic pipeline",
                "role": "baseline" if index == 0 else f"follow-up {index}",
                "time": row["date"],
                "unit": row["unit"],
                "value": row["value"],
            }
        )
    labels = list(dict.fromkeys(row["measurement"] for row in rows))
    return {
        "objective": request["question"],
        "question": request["question"],
        "measurement": "; ".join(labels),
        "observations": rows,
        "available_evidence": list(rep.AVAILABLE_EVIDENCE),
        "missing_evidence": list(rep.MISSING_EVIDENCE),
        "football_context": dict(rep.FOOTBALL_CONTEXT),
        "protocol": FAMILY_FREE_PROTOCOL,
        "source_documentation": rep.SOURCE_DOCUMENTATION,
    }


def recover_operational(historical: dict[str, Any]) -> dict[str, Any]:
    """Invert ``R-hist-eq`` to ``R-op``. Equality on every case proves information equivalence."""
    inverse = _label_inverse()
    if historical["objective"] != historical["question"]:
        raise DesignError("R-hist-eq objective is not the question verbatim")
    rows = []
    for index, row in enumerate(historical["observations"]):
        if row["role"] != ("baseline" if index == 0 else f"follow-up {index}"):
            raise DesignError("R-hist-eq role is not positional")
        rows.append(
            {
                "date": row["time"],
                "measurement": inverse["measurement"][row["measurement"]],
                "protocol": inverse["protocol"][row["protocol"]],
                "device": inverse["device"][row["device"]],
                "value": row["value"],
                "unit": row["unit"],
            }
        )
    return {
        "question": historical["question"],
        "observations": rows,
        "requested_claims": {"measurement": [], "relationship": []},
    }


def information_equivalence() -> dict[str, Any]:
    """Mechanical proof over the frozen cohort; refused on the first non-invertible case."""
    cases = a1_cases.load_manifest()["cases"]
    for case in cases:
        operational = rep.operational_request(case)
        recovered = recover_operational(equivalent_historical_request(case))
        if v3.canonical(recovered) != v3.canonical(operational):
            raise DesignError(f"{case['case_id']}: R-hist-eq does not invert to R-op")
    enriched = sum(
        1
        for case in cases
        if rep.historical_request(case)["measurement"]
        != equivalent_historical_request(case)["measurement"]
    )
    return {
        "cases": len(cases),
        "invertible": len(cases),
        "e_hist_measurement_differs": enriched,
        "e_hist_extra_fields": ["comparability_evidence", "stated measurement", "protocol"],
    }


def request_for(representation: str, case: dict[str, Any]) -> dict[str, Any]:
    if "request" in case:
        if representation not in {"D6-retrospective", *D7_VARIANTS}:
            raise DesignError(f"{case['case_id']} only supports its own frozen request")
        frozen: dict[str, Any] = case["request"]
        return frozen
    builders = {
        "R-op": rep.operational_request,
        "R-hist-eq": equivalent_historical_request,
        "E-hist": rep.historical_request,
        "E-op": rep.enriched_request,
        "D3-constant-claims": rep.constant_claims_request,
        "D4-human": rep.humanised_request,
    }
    if representation not in builders:
        raise DesignError(f"unknown v2 representation: {representation}")
    return builders[representation](case)


# --------------------------------------------------------------------------- H2 probes

D7_VARIANTS = ("D7-full", "D7-observations-only", "D7-question-only", "D7-intent-swap")
TEXT_FIELDS = ("objective", "question")


@functools.lru_cache(maxsize=1)
def probe_examples() -> tuple[dict[str, Any], ...]:
    from projects.action.contracts import a02_v3_decision as decision
    from projects.action.operations import a1_shortcut

    return tuple(a1_shortcut.probe_examples(decision.load_protocol()))


def _rank(*parts: Any) -> str:
    return v3.sha256("/".join(str(part) for part in ("A1-V2-SWAP", *parts)).encode())


def swap_donor(example: dict[str, Any], pool: tuple[dict[str, Any], ...]) -> dict[str, Any] | None:
    """Deterministic, gold-aware donor: another family, same observation count, other class.

    The donor's intent text asks for a different analysis class over the same number of rows, so a
    model that reads intent must move away from the original class. A donor with the same
    ``measurement`` label is preferred so the text never names a foreign measurement. Items with
    no admissible donor (single-observation families) are excluded from the swap arm and counted.
    """
    count = len(example["request"]["observations"])
    klass = example["gold_action"]["analysis_class"]
    candidates = [
        donor
        for donor in pool
        if donor["family"] != example["family"]
        and len(donor["request"]["observations"]) == count
        and donor["gold_action"]["analysis_class"] != klass
    ]
    if not candidates:
        return None
    same = [
        donor
        for donor in candidates
        if donor["request"].get("measurement") == example["request"].get("measurement")
    ]
    chosen = same or candidates
    return min(chosen, key=lambda donor: _rank(example["index"], donor["index"]))


def _d7_request(example: dict[str, Any], variant: str, donor: dict[str, Any] | None) -> Any:
    request = example["request"]
    if variant == "D7-full":
        return request
    if variant == "D7-observations-only":
        return {"observations": request["observations"]}
    if variant == "D7-question-only":
        return {**{field: request[field] for field in TEXT_FIELDS}, "observations": []}
    if variant == "D7-intent-swap":
        assert donor is not None
        return {**request, **{field: donor["request"][field] for field in TEXT_FIELDS}}
    raise DesignError(f"unknown D7 variant: {variant}")


def probe_cases(variant: str) -> list[dict[str, Any]]:
    pool = probe_examples()
    cases = []
    for example in pool:
        donor = swap_donor(example, pool) if variant == "D7-intent-swap" else None
        if variant == "D7-intent-swap" and donor is None:
            continue
        case = {
            "case_id": f"d7v2-{example['family'].lower()}-{example['index']}",
            "cluster": f"d7-{example['family']}",
            "stratum": example["family"],
            "family": example["family"],
            "request": _d7_request(example, variant, donor),
            "gold": v3.normalize_action(example["gold_action"]),
            "source_example": f"{example['split']}:{example['seed']}:{example['index']}",
        }
        if donor is not None:
            case["donor"] = {
                "family": donor["family"],
                "analysis_class": donor["gold_action"]["analysis_class"],
                "source_example": f"{donor['split']}:{donor['seed']}:{donor['index']}",
            }
        cases.append(case)
    return cases


def probe_reference() -> dict[str, Any]:
    """Gold-only CPU references for the D7 class metric, fixed before any output exists."""
    from collections import Counter

    pool = probe_examples()
    classes = Counter(example["gold_action"]["analysis_class"] for example in pool)
    by_count: dict[int, Counter[str]] = {}
    for example in pool:
        count = len(example["request"]["observations"])
        by_count.setdefault(count, Counter())[example["gold_action"]["analysis_class"]] += 1
    cardinality = sum(max(counter.values()) for counter in by_count.values())
    return {
        "items": len(pool),
        "majority_class": classes.most_common(1)[0][0],
        "majority_class_rate": classes.most_common(1)[0][1] / len(pool),
        "cardinality_optimal_class_rate": cardinality / len(pool),
        "swap_items": len(probe_cases("D7-intent-swap")),
        "swap_excluded_no_donor": len(pool) - len(probe_cases("D7-intent-swap")),
    }


# --------------------------------------------------------------------------- conditions


def item_id(arm: str, case_id: str) -> str:
    """Opaque transported identity: neither the stratum, family nor case name leaks."""
    return "i" + v3.sha256(f"A1-V2/{arm}/{case_id}".encode())[:20]


def condition(
    *,
    arm: str,
    role: str,
    model: str,
    representation: str,
    decoder: str,
    system: str,
    cases: list[dict[str, Any]],
    fewshot: str = "0",
) -> dict[str, Any]:
    items = []
    for case in cases:
        request = request_for(representation, case)
        messages = render_messages(request, system, fewshot)
        ids = visible_ids(request, messages)
        items.append(
            {
                "item_id": item_id(arm, case["case_id"]),
                "case_id": case["case_id"],
                "cluster": case["cluster"],
                "stratum": case["stratum"],
                "visible_ids": len(ids),
                "request_sha256": request_sha256(request),
                "prompt_sha256": prompt_sha256(messages),
            }
        )
    body = {
        "schema": CONDITION_SCHEMA,
        "arm": arm,
        "role": role,
        "model": model,
        "representation": representation,
        "decoder": decoder,
        "system": system,
        "fewshot": fewshot,
        "labels": {
            "model": MODELS[model],
            "representation": REPRESENTATION_LABEL[representation],
            "decoder": DECODERS[decoder],
            "system": rep.SYSTEM_PROMPT_LABEL[system],
            "fewshot": FEWSHOT[fewshot],
        },
        "items": items,
    }
    body["condition_sha256"] = v3.sha256(v3.canonical(body).encode())
    return body


def principal(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        condition(
            arm=f"P-{model}-{representation}-{decoder}",
            role="PRINCIPAL_FACTORIAL",
            model=model,
            representation=representation,
            decoder=decoder,
            system="S-hist",
            cases=cases,
        )
        for model in ("M0", "M1")
        for representation in ("R-hist-eq", "R-op")
        for decoder in ("N", "C1")
    ]


DIAGNOSTIC_SPECS = (
    ("D1-corrected-system", "DIAGNOSTIC", "M1", "R-op", "S-corrected", "0"),
    ("D1-corrected-system-hist", "DIAGNOSTIC", "M1", "R-hist-eq", "S-corrected", "0"),
    ("D2-enriched-objective", "DIAGNOSTIC_ASSISTED", "M1", "E-op", "S-hist", "0"),
    ("D3-constant-claims", "DIAGNOSTIC", "M1", "D3-constant-claims", "S-hist", "0"),
    ("D4-human-labels", "DIAGNOSTIC", "M1", "D4-human", "S-hist", "0"),
    ("D5-three-shot", "DIAGNOSTIC_FEWSHOT", "M1", "R-op", "S-hist", "3"),
    ("D5-three-shot-m0", "DIAGNOSTIC_FEWSHOT", "M0", "R-op", "S-hist", "3"),
    ("D8-enriched-history", "DIAGNOSTIC_ASSISTED", "M1", "E-hist", "S-hist", "0"),
)


def diagnostics(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        condition(
            arm=arm,
            role=role,
            model=model,
            representation=representation,
            decoder="C1",
            system=system,
            cases=cases,
            fewshot=fewshot,
        )
        for arm, role, model, representation, system, fewshot in DIAGNOSTIC_SPECS
    ]


PROBE_SPECS = (
    ("D7-M1-full", "M1", "D7-full"),
    ("D7-M0-full", "M0", "D7-full"),
    ("D7-M1-observations-only", "M1", "D7-observations-only"),
    ("D7-M1-question-only", "M1", "D7-question-only"),
    ("D7-M1-intent-swap", "M1", "D7-intent-swap"),
    ("D7-M0-intent-swap", "M0", "D7-intent-swap"),
)


def shortcut_probes() -> list[dict[str, Any]]:
    return [
        condition(
            arm=arm,
            role="SHORTCUT_PROBE",
            model=model,
            representation=variant,
            decoder="C1",
            system="S-hist",
            cases=probe_cases(variant),
        )
        for arm, model, variant in PROBE_SPECS
    ]


def retrospective() -> dict[str, Any]:
    """D6, bound by digest: it can only be rebuilt where the private RES-774 root exists."""
    from projects.action.operations import a1_retrospective

    if not a1_retrospective.available():
        return {"available": False, "conditions": []}
    conditions = [
        condition(
            arm=f"D6-M0-{decoder}",
            role="RETROSPECTIVE_NOT_FINAL_EVIDENCE",
            model="M0",
            representation="D6-retrospective",
            decoder=decoder,
            system="S-hist",
            cases=a1_retrospective.cohort_cases(),
        )
        for decoder in ("N", "C1")
    ]
    return {
        "available": True,
        "conditions": conditions,
        "digest": v3.sha256(v3.canonical(conditions).encode()),
    }


D6_GENERATIONS = 192


def manifest() -> dict[str, Any]:
    cases = a1_cases.load_manifest()["cases"]
    conditions = [*principal(cases), *diagnostics(cases), *shortcut_probes()]
    arms = [entry["arm"] for entry in conditions]
    if len(set(arms)) != len(arms):
        raise DesignError("duplicate v2 arm")
    identities = [item["item_id"] for entry in conditions for item in entry["items"]]
    if len(set(identities)) != len(identities):
        raise DesignError("v2 opaque item ids collide")
    for entry in conditions:
        if entry["role"] != "SHORTCUT_PROBE":
            prompts = [item["prompt_sha256"] for item in entry["items"]]
            if len(set(prompts)) != len(prompts):
                raise DesignError(f"{entry['arm']} renders duplicate prompts")
    planned = sum(len(entry["items"]) for entry in conditions)
    return {
        "schema": SEAL_SCHEMA,
        "supersedes": {"seal": "call-manifest-v1.json", "sha256": V1_SEAL_SHA256},
        "case_manifest_sha256": a1_cases.load_manifest()["manifest_sha256"],
        "information_equivalence": information_equivalence(),
        "probe_reference": probe_reference(),
        "conditions": conditions,
        "planned_conditions": len(conditions),
        "planned_generations": planned,
        "retrospective": retrospective(),
        "retrospective_planned_generations": D6_GENERATIONS,
        "total_planned_generations": planned + D6_GENERATIONS,
        "priority": [
            "PRINCIPAL_FACTORIAL",
            "DIAGNOSTIC",
            "DIAGNOSTIC_ASSISTED",
            "DIAGNOSTIC_FEWSHOT",
            "SHORTCUT_PROBE",
            "RETROSPECTIVE_NOT_FINAL_EVIDENCE",
        ],
    }


def load_manifest() -> dict[str, Any]:
    """Re-derive the CI-verifiable surface byte-for-byte; bind D6 by digest."""
    data = SEAL_PATH.read_bytes()
    recorded = v3.json_object(data.decode("utf-8"))
    if data != (v3.canonical(recorded) + "\n").encode():
        raise DesignError("A1 v2 call manifest is not canonical JSON")
    if recorded.get("schema") != SEAL_SCHEMA:
        raise DesignError("A1 v2 call manifest schema differs")
    derived = manifest()
    recorded_d6 = recorded.pop("retrospective", {})
    derived_d6 = derived.pop("retrospective", {})
    if recorded != derived:
        raise DesignError("A1 v2 call manifest differs from the current renderers")
    digest = recorded_d6.get("digest")
    if not isinstance(digest, str) or len(digest) != 64:
        raise DesignError("A1 v2 retrospective digest is absent or malformed")
    if derived_d6.get("available") and digest != derived_d6.get("digest"):
        raise DesignError("A1 v2 retrospective conditions differ from their sealed digest")
    return v3.json_object(data.decode("utf-8"))


def all_conditions(sealed: dict[str, Any]) -> list[dict[str, Any]]:
    conditions = list(sealed["conditions"])
    if sealed["retrospective"].get("available"):
        conditions.extend(sealed["retrospective"]["conditions"])
    return conditions


# --------------------------------------------------------------------------- D6 parity


def d6_historical_prompts() -> dict[str, set[str]]:
    """RES-774 receipt prompt digests per item (both decoders). Private evidence only."""
    from projects.action.operations import a1_retrospective

    path = a1_retrospective.CAMPAIGN / "committed/out/outputs.jsonl"
    prompts: dict[str, set[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)["record"]
        prompts.setdefault(record["item_id"], set()).add(
            record["receipt"]["proposal"]["prompt_sha256"]
        )
    return prompts


def d6_parity(tokenizer: Any) -> dict[str, Any]:
    """Tokenizer-level parity of every D6 prompt with the historical RES-774 receipts."""
    from projects.action.operations import a1_retrospective

    historical = d6_historical_prompts()
    kwargs = {
        "enable_thinking": False,
        "strftime_now": v3.ACTION_TEMPLATE_DATE.strftime,
        "xml_tools": [v3.tool_schema()],
    }
    matched = 0
    messages_equal = 0
    mismatches = []
    for case in a1_retrospective.cohort_cases():
        messages = render_messages(case["request"], "S-hist", "0")
        if messages == v3.build_action_messages(case["request"]):
            messages_equal += 1
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **kwargs
        )
        digest = v3.sha256(rendered.encode())
        expected = historical.get(case["source_item_id"], set())
        if expected == {digest}:
            matched += 1
        else:
            mismatches.append(case["source_item_id"])
    return {
        "items": len(historical),
        "messages_equal_deployed_builder": messages_equal,
        "rendered_prompt_digest_equal_res774": matched,
        "mismatches": mismatches,
        "historical_receipts": sum(len(value) for value in historical.values()),
    }


# --------------------------------------------------------------------------- smoke and order


def smoke_work() -> dict[str, Any]:
    from projects.action.operations import a1_payload

    value = v3.json_object(SMOKE_PATH.read_text(encoding="utf-8"))
    if value.get("purpose") != "DEVELOPMENT_ONLY_EXECUTION_CHECK":
        raise DesignError("A1 smoke input is not marked development-only")
    request = value["request"]
    messages = render_messages(request, "S-hist", "0")
    visible_ids(request, messages)
    return {
        "schema": a1_payload.SMOKE_SCHEMA,
        "purpose": "DEVELOPMENT_ONLY_EXECUTION_CHECK",
        "expectation": value["expectation"],
        "request": request,
        "request_sha256": request_sha256(request),
        "prompt_sha256": prompt_sha256(messages),
        "messages": messages,
        "conditions": list(a1_payload.SMOKE_CONDITIONS),
    }


WORK_ORDER_SCHEMA = "DYNAMISLM_A1_INFERENCE_WORK_ORDER_V2"


def load_principal_stage(path: Path = PRINCIPAL_STAGE_PATH) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    value = v3.json_object(raw.decode("utf-8"))
    if raw != (v3.canonical(value) + "\n").encode():
        raise DesignError("A1 principal-stage manifest is not canonical JSON")
    digest = v3.sha256(raw)
    _validate_principal_stage(value, digest, load_manifest())
    return value, digest


def _validate_principal_stage(stage: dict[str, Any], digest: str, sealed: dict[str, Any]) -> None:
    required = {
        "analysis",
        "analysis_plan_sha256",
        "call_manifest_sha256",
        "calls",
        "expected_arms",
        "role",
        "schema",
        "smoke_calls",
        "smoke_input_sha256",
        "stage",
    }
    principal = [entry for entry in sealed["conditions"] if entry["role"] == "PRINCIPAL_FACTORIAL"]
    expected_arms = [entry["arm"] for entry in principal]
    if (
        set(stage) != required
        or stage["schema"] != "DYNAMISLM_A1_PRINCIPAL_STAGE_V1"
        or stage["stage"] != "PRINCIPAL_ONLY_V1"
        or stage["role"] != "PRINCIPAL_FACTORIAL"
        or stage["call_manifest_sha256"] != v3.sha256(SEAL_PATH.read_bytes())
        or stage["analysis_plan_sha256"] != v3.sha256(PLAN_PATH.read_bytes())
        or stage["smoke_input_sha256"] != v3.sha256(SMOKE_PATH.read_bytes())
        or sorted(stage["expected_arms"]) != sorted(expected_arms)
        or stage["calls"] != sum(len(entry["items"]) for entry in principal)
        or stage["calls"] != 384
        or stage["smoke_calls"] != 4
        or not isinstance(stage["analysis"], dict)
        or digest != v3.sha256((v3.canonical(stage) + "\n").encode())
    ):
        raise DesignError("A1 principal-stage manifest differs from the frozen inputs")


@functools.lru_cache(maxsize=2)
def _local_cases(include_retrospective: bool = True) -> dict[str, dict[str, Any]]:
    cases = {case["case_id"]: case for case in a1_cases.load_manifest()["cases"]}
    if include_retrospective:
        from projects.action.operations import a1_retrospective

        if a1_retrospective.available():
            cases.update({case["case_id"]: case for case in a1_retrospective.cohort_cases()})
    return cases


@functools.cache
def _probe_index(variant: str) -> dict[str, dict[str, Any]]:
    return {case["case_id"]: case for case in probe_cases(variant)}


def case_for(condition_: dict[str, Any], case_id: str) -> dict[str, Any]:
    """Local-only case lookup for scoring; never reachable from the transported payload."""
    if condition_["representation"] in D7_VARIANTS:
        return _probe_index(condition_["representation"])[case_id]
    return _local_cases(include_retrospective=condition_["representation"] == "D6-retrospective")[
        case_id
    ]


def work_order(
    commit: str | None,
    *,
    require_retrospective: bool = True,
    stage_manifest: dict[str, Any] | None = None,
    stage_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Gold-free transported order with opaque item ids and the exact messages per call."""
    from projects.action.operations import a1_work_order

    sealed = load_manifest()
    present = bool(retrospective()["available"]) if stage_manifest is None else False
    if require_retrospective and not present:
        raise DesignError("the v2 work order requires the private RES-774 D6 cohort")
    conditions = list(sealed["conditions"])
    if present:
        conditions += sealed["retrospective"]["conditions"]
    if stage_manifest is not None:
        if stage_manifest_sha256 is None:
            raise DesignError("A1 principal-stage manifest digest is absent")
        _validate_principal_stage(stage_manifest, stage_manifest_sha256, sealed)
        conditions = [
            entry for entry in sealed["conditions"] if entry["role"] == "PRINCIPAL_FACTORIAL"
        ]
    representations = {entry["representation"] for entry in conditions}
    probes = {
        variant: {c["case_id"]: c for c in probe_cases(variant)}
        for variant in D7_VARIANTS
        if variant in representations
    }
    local = _local_cases(include_retrospective=stage_manifest is None)
    work = []
    for entry in conditions:
        items = []
        for item in entry["items"]:
            representation = entry["representation"]
            case = (probes[representation] if representation in D7_VARIANTS else local)[
                item["case_id"]
            ]
            request = request_for(representation, case)
            messages = render_messages(request, entry["system"], entry["fewshot"])
            if (
                request_sha256(request) != item["request_sha256"]
                or prompt_sha256(messages) != item["prompt_sha256"]
            ):
                raise DesignError(f"{entry['arm']}: digest drift at {item['case_id']}")
            items.append(
                {
                    "case_id": item["item_id"],
                    "cluster": item["item_id"],
                    "request": request,
                    "request_sha256": item["request_sha256"],
                    "prompt_sha256": item["prompt_sha256"],
                    "messages": messages,
                }
            )
        work.append(
            {
                key: entry[key]
                for key in (
                    "arm",
                    "role",
                    "model",
                    "representation",
                    "decoder",
                    "system",
                    "fewshot",
                    "condition_sha256",
                )
            }
            | {"items": items}
        )
    order = sealed["priority"]
    work.sort(key=lambda entry: order.index(entry["role"]))
    planned = sum(len(entry["items"]) for entry in work)
    if stage_manifest is not None and planned != stage_manifest["calls"]:
        raise DesignError("A1 principal-stage work order count differs")
    value = {
        "schema": WORK_ORDER_SCHEMA,
        "source_commit": commit,
        "sealed_manifest_sha256": hashlib.sha256(SEAL_PATH.read_bytes()).hexdigest(),
        "case_manifest_sha256": sealed["case_manifest_sha256"],
        "planned_conditions": len(work),
        "planned_generations": planned,
        "principal_generations": sum(
            len(entry["items"]) for entry in work if entry["role"] == "PRINCIPAL_FACTORIAL"
        ),
        "retrospective_included": present,
        "conditions": work,
        "smoke": smoke_work(),
        "priority": order,
    }
    if stage_manifest is not None:
        value.update(
            stage=stage_manifest["stage"],
            stage_manifest_sha256=stage_manifest_sha256,
        )
    a1_work_order.verify(value)
    return value


def main() -> None:
    value = manifest()
    SEAL_PATH.write_text(v3.canonical(value) + "\n", encoding="utf-8")
    digest = hashlib.sha256(SEAL_PATH.read_bytes()).hexdigest()
    print(
        f"A1_V2_CONDITIONS={value['planned_conditions']} "
        f"A1_V2_GENERATIONS={value['planned_generations']}+{D6_GENERATIONS} "
        f"manifest_sha256={digest}"
    )
    for entry in [*value["conditions"], *value["retrospective"]["conditions"]]:
        print(f"  {entry['arm']}: {len(entry['items'])} calls")


if __name__ == "__main__":
    main()
