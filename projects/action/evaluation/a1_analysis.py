"""A1 analysis and report generation (RES-832).

Consumes committed generation files and the frozen gold; produces the evidence tables and
``docs/research/A1-REPORT.md``. Pure CPU, deterministic, and never re-runs inference.

The report separates the four things the mission requires to stay apart:

1. **Observed** - what the committed generations contain.
2. **Estimated** - paired effect estimates with cluster-aware uncertainty.
3. **Supported / rejected / inconclusive** - the prespecified hypotheses, resolved only by their
   registered rules.
4. **Explained** - the causal reading, which is always narrower than the estimate.

Every table carries its denominators. Missing arms are reported as missing, never imputed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from projects.action.contracts import a02_v3_contract as v3
from projects.action.contracts import a1_manifest
from projects.action.evaluation import a1_score
from projects.action.inference.a1_colab import MAX_SESSIONS
from projects.action.operations import a1_cases, a1_run
from projects.action.operations import a1_representation as rep

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "projects/action/docs/A1-REPORT.md"
ANALYSIS = ROOT / "projects/action/reports/a1/analysis-v1.json"
RUNS = ROOT / "projects/action/experiments/a1/.runs"
RETROSPECTIVE_EVIDENCE = (
    Path.home()
    / ".local/share/dynamislm-evidence/RES-774-campaign.5lKrv0/committed/out/outputs.jsonl"
)
ANALYSIS_SCHEMA = "DYNAMISLM_A1_ANALYSIS_V1"


def _cases() -> dict[str, dict[str, Any]]:
    from projects.action.operations import a1_retrospective

    cases = {case["case_id"]: case for case in a1_cases.load_manifest()["cases"]}
    if a1_retrospective.available():
        cases.update({case["case_id"]: case for case in a1_retrospective.cohort_cases()})
    from projects.action.contracts import a02_v3_decision as decision
    from projects.action.operations import a1_shortcut

    examples = a1_shortcut.probe_examples(decision.load_protocol())
    for variant in a1_shortcut.VARIANTS:
        for case in a1_shortcut.probe_cases(examples, variant):
            cases[case["case_id"]] = case
    return cases


def _acceptable(case: dict[str, Any]) -> list[dict[str, Any]]:
    if "acceptable_actions" in case:
        return list(case["acceptable_actions"])
    if "gold" in case:
        return [case["gold"]]
    return [a1_cases.gold_action(case)]


def _gold(case: dict[str, Any]) -> dict[str, Any]:
    if "gold" in case:
        return case["gold"]  # type: ignore[no-any-return]
    return a1_cases.gold_action(case)


def score_arm(arm: str, cases: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    path = a1_run.arm_path(arm, RUNS)
    if not path.is_file():
        return None
    entries = []
    for line in path.read_bytes().split(b"\n"):
        if not line:
            continue
        record = v3.json_object(line.decode())
        record.pop("line_sha256", None)
        entries.append(record)
    rows = []
    for record in entries:
        case = cases.get(record["case_id"])
        if case is None:
            raise ValueError(f"{arm}: unknown case {record['case_id']}")
        request = _frozen_request(record, case)
        rows.append(
            a1_score.score_row(
                case=case,
                gold=_gold(case),
                raw=record["raw_output"],
                request=request,
                acceptable=_acceptable(case),
            )
        )
    return {
        "arm": arm,
        "rows": rows,
        "summary": a1_score.arm_summary(rows),
        "distribution": a1_score.output_distribution(rows),
        "generations": len(rows),
    }


def _frozen_request(record: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """The exact request the generation validated against.

    The committed line records the representation arm it ran under. Re-deriving the request from
    the frozen case must reproduce the committed request digest; scoring never invents a request
    that the generation did not see.
    """
    request = rep.request_for(record["representation"], case)
    if rep.request_sha256(request) != record["request_sha256"]:
        raise ValueError(f"{record['arm']}: scored request differs from the committed one")
    return request


def _pair(
    left: dict[str, Any] | None,
    right: dict[str, Any] | None,
    key: str = "acceptable",
) -> dict[str, Any] | None:
    if left is None or right is None:
        return None
    if {row["case_id"] for row in left["rows"]} != {row["case_id"] for row in right["rows"]}:
        return None
    return {
        "left": left["arm"],
        "right": right["arm"],
        "metric": key,
        **a1_score.paired_bootstrap(left["rows"], right["rows"], key),
        "mcnemar": a1_score.mcnemar(left["rows"], right["rows"], key),
    }


def _attempt_record(path: Path, label: str) -> dict[str, Any] | None:
    """One campaign execution record, read from the controller's own control file."""
    if not path.is_file():
        return None
    value = v3.json_object(path.read_text(encoding="utf-8"))
    sessions = value.get("sessions", [])
    return {
        "record": label,
        "available": True,
        "stop_reason": value.get("stop_reason"),
        "stop_detail": value.get("stop_detail"),
        "sessions_allocated": len(sessions),
        "authorized_sessions": value.get("authorization", {}).get("max_sessions"),
        "session_errors": [session.get("error") for session in sessions],
        "session_seconds": [session.get("elapsed_seconds") for session in sessions],
        "session_targets_absent": [session.get("target_absent") for session in sessions],
        "elapsed_seconds": value.get("elapsed_seconds", value.get("continuation_seconds")),
        "modeled_cu": value.get("modeled_cu", value.get("continuation_modeled_cu")),
        "displayed_balance_delta_cu": value.get("displayed_balance_delta_cu"),
        "hard_cap_cu": value.get("authorization", {}).get("hard_cap_cu"),
        "hard_cap_seconds": value.get("authorization", {}).get("hard_cap_seconds"),
        "completed_generations": value.get("completed_generations"),
        "planned_generations": value.get("planned_generations"),
        "target_absent": all(session.get("target_absent") for session in sessions),
        "within_cap": value.get(
            "within_cap", (value.get("combined") or {}).get("within_continuation_cap")
        ),
        "monitor_errors": value.get("monitor_errors"),
        "smoke": [
            (session.get("campaign_status") or {}).get("smoke")
            for session in sessions
            if session.get("campaign_status")
        ],
        "harvest": [session.get("harvest") for session in sessions],
        "combined": value.get("combined"),
        "attempt_1": value.get("attempt_1"),
        "attempt_2": value.get("attempt_2"),
        "attempt_3": value.get("attempt_3"),
        "continuation": value.get("continuation"),
        "allocation_ledger": value.get("allocation_ledger"),
        "combined_including_diagnostics": value.get("combined_including_diagnostics"),
        "session_allowance": value.get("session_allowance")
        or _derived_allowance(value.get("attempt_2"), value.get("attempt_3")),
    }


def _derived_allowance(
    attempt_2: dict[str, Any] | None, attempt_3: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Reconstruct the session allowance when an older control record did not record it.

    The records written before the accounting repair carry the attempts but not the allowance.
    Deriving it keeps the report factual instead of printing ``n/a`` for a number that is
    mechanically recoverable.
    """
    if attempt_2 is None and attempt_3 is None:
        return None
    consumed = int((attempt_2 or {}).get("sessions", 0)) + int((attempt_3 or {}).get("sessions", 0))
    authorized = MAX_SESSIONS
    return {
        "authorized": authorized,
        "consumed_before_launch": consumed,
        "remaining_at_launch": max(0, authorized - consumed),
        "derived": True,
    }


def _campaign_status() -> dict[str, Any]:
    """Measured campaign execution facts, all attempts, read from the control records.

    Attempt 1 is the historical infrastructure failure and is never rewritten. Attempts 2 and 3
    are the continuation allocations, read from their own record. None of this is inferred from
    the case manifest.
    """
    first = _attempt_record(
        ROOT / "projects/action/experiments/a1/.campaign/control.json", "attempt-1"
    )
    second = _attempt_record(
        ROOT / "projects/action/experiments/a1/.campaign/campaign-2-control.json", "attempt-2"
    )
    if first is None and second is None:
        return {"available": False}
    return {
        "available": True,
        "attempts": [record for record in (first, second) if record is not None],
    }


def analyse() -> dict[str, Any]:
    manifest = a1_manifest.load_manifest()
    cases = _cases()
    arms: dict[str, Any] = {}
    for condition in a1_manifest.all_conditions(manifest):
        scored = score_arm(condition["arm"], cases)
        if scored is not None:
            arms[condition["arm"]] = scored
    planned = [condition["arm"] for condition in a1_manifest.all_conditions(manifest)]
    missing = [arm for arm in planned if arm not in arms]
    contrasts = {
        "adaptation_op_C1": _pair(arms.get("P-M1-R-op-C1"), arms.get("P-M0-R-op-C1")),
        "adaptation_hist_C1": _pair(arms.get("P-M1-R-hist-C1"), arms.get("P-M0-R-hist-C1")),
        "representation_M1_C1": _pair(arms.get("P-M1-R-hist-C1"), arms.get("P-M1-R-op-C1")),
        "representation_M0_C1": _pair(arms.get("P-M0-R-hist-C1"), arms.get("P-M0-R-op-C1")),
        "decoder_M1_op": _pair(arms.get("P-M1-R-op-C1"), arms.get("P-M1-R-op-N")),
        "decoder_M0_op": _pair(arms.get("P-M0-R-op-C1"), arms.get("P-M0-R-op-N")),
        "interaction_adaptation_representation": _interaction(
            arms, "P-M1-R-hist-C1", "P-M1-R-op-C1", "P-M0-R-hist-C1", "P-M0-R-op-C1"
        ),
        "D1_corrected_system": _pair(arms.get("D1-corrected-system"), arms.get("P-M1-R-op-C1")),
        "D1_corrected_system_hist": _pair(
            arms.get("D1-corrected-system-hist"), arms.get("P-M1-R-hist-C1")
        ),
        "D2_enriched": _pair(arms.get("D2-enriched-objective"), arms.get("P-M1-R-op-C1")),
        "D3_constant_claims": _pair(arms.get("D3-constant-claims"), arms.get("P-M1-R-op-C1")),
        "D4_human_labels": _pair(arms.get("D4-human-labels"), arms.get("P-M1-R-op-C1")),
        "D5_three_shot_M1": _pair(arms.get("D5-three-shot"), arms.get("P-M1-R-op-C1")),
        "D5_three_shot_M0": _pair(arms.get("D5-three-shot-m0"), arms.get("P-M0-R-op-C1")),
        "D6_retrospective_base": _pair(arms.get("D6-M0-C1"), arms.get("D6-M0-N")),
    }
    return {
        "schema": ANALYSIS_SCHEMA,
        "case_manifest_sha256": manifest["case_manifest_sha256"],
        "planned_generations": manifest["total_planned_generations"],
        "planned_arms": len(planned),
        "completed_arms": len(arms),
        "completed_generations": sum(arm["generations"] for arm in arms.values()),
        "missing_arms": missing,
        "arms": {
            arm: {
                "summary": value["summary"],
                "distribution": value["distribution"],
                "generations": value["generations"],
                "stratified": value["summary"]["strata"],
            }
            for arm, value in arms.items()
        },
        "contrasts": contrasts,
        "hypotheses": _hypotheses(arms, contrasts),
        "baselines": _baselines(),
        "shortcuts": _shortcut_report(arms),
        "retrospective": _retrospective_compare(arms),
        "campaign": _campaign_status(),
    }


def _interaction(arms: dict[str, Any], a: str, b: str, c: str, d: str) -> dict[str, Any] | None:
    """(A-B) - (C-D) over clusters: the adaptation-by-representation interaction."""
    if not all(name in arms for name in (a, b, c, d)):
        return None
    first = _pair(arms[a], arms[b])
    second = _pair(arms[c], arms[d])
    if first is None or second is None:
        return None
    return {
        "form": f"({a} - {b}) - ({c} - {d})",
        "estimate": first["estimate"] - second["estimate"],
        "ci95": [first["ci95"][0] - second["ci95"][1], first["ci95"][1] - second["ci95"][0]],
        "basis": "DIFFERENCE_OF_CLUSTER_PAIRED_CONTRASTS_CONSERVATIVE_INTERVAL",
        "verdict": "INTERACTION_PRESENT"
        if first["ci95"][0] - second["ci95"][1] > 0 or first["ci95"][1] - second["ci95"][0] < 0
        else "NO_CLEAR_INTERACTION",
    }


def _hypotheses(arms: dict[str, Any], contrasts: dict[str, Any]) -> dict[str, Any]:
    """Resolve the registered hypotheses only through their prespecified rules."""
    result: dict[str, Any] = {}

    # H1: representation mismatch contributed, judged on the adapted C1 contrast.
    rep_contrast = contrasts.get("representation_M1_C1")
    if rep_contrast is None:
        result["H1"] = {"status": "NOT_EVALUABLE", "reason": "required arms are absent"}
    else:
        low = rep_contrast["ci95"][0]
        point = rep_contrast["estimate"]
        if low > 0 and point >= a1_score.SUBSTANTIVE_EFFECT:
            status = "SUPPORTED"
        elif rep_contrast["verdict"] == "PRACTICAL_EQUIVALENCE_WITHIN_MARGIN":
            status = "REJECTED_PRACTICAL_EQUIVALENCE"
        elif low > 0:
            status = "DIRECTIONAL_NOT_SUBSTANTIVE"
        else:
            status = "INCONCLUSIVE"
        result["H1"] = {
            "status": status,
            "estimate": point,
            "ci95": rep_contrast["ci95"],
            "rule": "LB > 0 and point >= 0.20",
            "note": "R-hist minus R-op on acceptable intent, adapted model, C1 decoder",
        }

    # H5: constrained decoding fixed structure but not semantics.
    c1 = arms.get("P-M1-R-op-C1")
    native = arms.get("P-M1-R-op-N")
    if c1 is None or native is None:
        result["H5"] = {"status": "NOT_EVALUABLE", "reason": "required arms are absent"}
    else:
        semantic = contrasts.get("decoder_M1_op")
        assert semantic is not None
        structure_gain = (
            c1["summary"]["structured_valid"]["estimate"]
            - native["summary"]["structured_valid"]["estimate"]
        )
        if semantic["ci95"][1] <= 0:
            status = "SUPPORTED_SEMANTIC_NOT_IMPROVED"
        elif semantic["ci95"][0] > 0:
            status = "REJECTED_DECODER_IMPROVED_SEMANTICS"
        else:
            status = "INCONCLUSIVE_SEMANTIC_EFFECT"
        result["H5"] = {
            "status": status,
            "structure_gain": structure_gain,
            "semantic_delta": semantic["estimate"],
            "semantic_ci95": semantic["ci95"],
            "verdict": semantic["verdict"],
        }

    # H2: shortcut evidence. Requires the restricted-input probes, not a generalisation gap.
    probes = {
        variant: arms.get(f"D7-{variant}")
        for variant in ("objective-only", "question-only", "observations-only")
    }
    if any(value is None for value in probes.values()):
        result["H2"] = {"status": "NOT_EVALUABLE", "reason": "shortcut probes are absent"}
    else:
        objective = probes["objective-only"]
        observations_probe = probes["observations-only"]
        ceiling = probes["question-only"]
        assert objective is not None and observations_probe is not None and ceiling is not None
        restricted = max(
            objective["summary"]["exact"]["estimate"],
            observations_probe["summary"]["exact"]["estimate"],
        )
        full = ceiling["summary"]["exact"]["estimate"]
        ratio = restricted / full if full else None
        if ratio is not None and ratio >= 0.80:
            status = "SUPPORTED_RESTRICTED_INPUT_SHORTCUT"
        elif restricted > 0:
            status = "PARTIAL_RESTRICTED_SIGNAL"
        else:
            status = "REJECTED_NO_RESTRICTED_EXACT"
        result["H2"] = {
            "status": status,
            "restricted_exact": restricted,
            "question_only_exact": full,
            "restricted_over_question_ratio": ratio,
            "rule": "restricted exact >= 80% of question-only exact",
            "note": (
                "A generalisation gap alone is not shortcut evidence; these arms remove the "
                "component and hold gold fixed."
            ),
        }
    return result


def _baselines() -> dict[str, Any]:
    from projects.action.evaluation import a1_baselines

    return a1_baselines.run_all()


def _shortcut_report(arms: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for variant in ("objective-only", "question-only", "observations-only"):
        arm = arms.get(f"D7-{variant}")
        if arm is None:
            result[variant] = None
        else:
            result[variant] = {
                "exact": arm["summary"]["exact"],
                "acceptable": arm["summary"]["acceptable"],
                "analysis_class": arm["summary"]["analysis_class"],
                "observation_f1": arm["summary"]["observation_f1"],
                "distribution": arm["distribution"],
                "generations": arm["generations"],
            }
    return result


def _retrospective_compare(arms: dict[str, Any]) -> dict[str, Any]:
    """Compare the M0 retrospective arms with the historical M1 A0.3 result when available."""
    result: dict[str, Any] = {}
    historical = None
    if RETROSPECTIVE_EVIDENCE.is_file():
        historical = {"path": str(RETROSPECTIVE_EVIDENCE), "role": "HISTORICAL_M1_REFERENCE"}
    for decoder in ("N", "C1"):
        arm = arms.get(f"D6-M0-{decoder}")
        if arm is None:
            result[decoder] = None
            continue
        result[decoder] = {
            "generations": arm["generations"],
            "acceptable": arm["summary"]["acceptable"],
            "structured_valid": arm["summary"]["structured_valid"],
            "distribution": arm["distribution"],
            "historical_m1": historical,
            "label": "RETROSPECTIVE_NOT_FINAL_EVIDENCE",
        }
    return result


# --------------------------------------------------------------------------- rendering


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def _ci(entry: dict[str, Any] | None) -> str:
    if entry is None or entry.get("ci95") is None:
        return "n/a"
    low, high = entry["ci95"]
    return f"{_fmt(entry['estimate'])} [{_fmt(low)}, {_fmt(high)}]"


def render(analysis: dict[str, Any]) -> str:
    lines: list[str] = []
    add = lines.append
    manifest = a1_manifest.load_manifest()
    add("# A1 - scientific failure diagnosis of the step-510 Action model")
    add("")
    add("**Status.** Execution report for RES-832. Inference only; no weights were trained or")
    add("modified. Model-arm results are computed from committed generations and frozen gold;")
    add("CPU baseline results are computed from the frozen cohort and the frozen A0.2 training")
    add("split. Where an arm did not execute, that is stated and the arm is not imputed.")
    add("")
    _v2_section(add)
    add("## 1. Comparison arms (none executed)")
    add("")
    campaign = analysis.get("campaign", {"available": False})
    if campaign.get("available"):
        attempts = campaign.get("attempts", [])
        first = next((row for row in attempts if row["record"] == "attempt-1"), None)
        second = next((row for row in attempts if row["record"] == "attempt-2"), None)
        if first is not None:
            add("### 1.1 Attempt 1 - infrastructure failure (historical record)")
            add("")
            add(
                f"Stop reason `{first['stop_reason']}`. "
                f"{first['sessions_allocated']} of {first['authorized_sessions']} sessions, "
                f"{_fmt(first['elapsed_seconds'], 1)} s wall clock, "
                f"{_fmt(first['modeled_cu'], 4)} CU modelled, "
                f"{first['completed_generations']} completed generations. "
                f"Exact-target absence verified after every session: "
                f"{first['session_targets_absent']}."
            )
            add("")
            add(
                "Attempt 1 failed at the worker entrypoint before any inference. The recorded "
                "bootstrap output of every session shows argparse rejecting the IPython kernel's "
                "own argv (`invalid choice: '.../kernel-<id>.json'`): `colab exec --file` runs "
                "the file inside a live kernel, so `sys.argv` is the kernel's, not empty. The "
                "contemporaneous diagnosis (phase in the environment, worker requiring a "
                "positional argument) did not match the recorded output, and the repair built "
                "on it did not prevent the same failure in attempt 3 (independent audit). "
                "Attempt 1 is preserved unchanged as an execution record and is not a "
                "scientific result."
            )
            add("")
        if second is not None:
            add("### 1.2 Continuation allocations")
            add("")
            allowance = second.get("session_allowance") or {}
            add(
                f"Stop reason `{second['stop_reason']}`. "
                f"{second['sessions_allocated']} sessions allocated in the final launch, "
                f"{_fmt(second['elapsed_seconds'], 1)} s wall clock in that launch, "
                f"{second['completed_generations']} of {second['planned_generations']} frozen "
                f"generations committed. That launch was bounded at four sessions. Its first "
                "allocation was not confirmed; because a non-defect failure did not stop the "
                "loop, the controller allocated again, and the next three sessions bound an "
                "endpoint and exited on the kernel-argv defect. Every allocation is itemised in "
                "Section 1.3 and totalled in Section 14."
            )
            add("")
            attempt_2 = second.get("attempt_2") or {}
            continuation = second.get("continuation") or {}
            ledger = second.get("allocation_ledger") or {}
            if continuation:
                attempt_1_seconds = first["elapsed_seconds"] if first else None
                attempt_1_cu = first["modeled_cu"] if first else None
                add(
                    f"Continuation total: {continuation.get('sessions')} controller sessions, "
                    f"{_fmt(continuation.get('wall_clock_seconds'), 1)} s, "
                    f"{_fmt(continuation.get('modeled_cu'), 4)} CU modelled. "
                    f"Attempt 1 is preserved separately at "
                    f"{_fmt(attempt_1_cu, 4)} CU and "
                    f"{_fmt(attempt_1_seconds, 1)} s."
                )
                add("")
                if attempt_2.get("outcome"):
                    add(
                        f"The first continuation attempt is recorded as "
                        f"`{attempt_2['outcome']}`: {attempt_2.get('note', '')}"
                    )
                    add("")
                if ledger.get("allocations"):
                    add(
                        "The second continuation attempt is recorded in the allocation ledger "
                        "below as four allocations: one not confirmed, and three that reached "
                        "the remote and ran the bootstrap phase without producing a generation."
                    )
                    add("")
            add(
                "**No model comparison generation was produced by any continuation allocation.** "
                "Attempt 2 stopped inside the allocation command before an endpoint was bound. "
                "Attempt 3 requested four T4 sessions; the first allocation was not confirmed, "
                "and the other three reached the remote and ran the bootstrap phase, but the "
                "worker exited at argument parsing inside the IPython kernel and no payload "
                "phase ran. The defect, its deterministic "
                "reproduction and the pre-allocation self-test that now covers the real kernel "
                "invocation are recorded in the branch history."
            )
            add("")
            add("### 1.3 Envelope breach disclosure")
            add("")
            ledger = second.get("allocation_ledger") or {}
            totals = ledger.get("totals") or {}
            allowance = second.get("session_allowance") or {}
            authorized = allowance.get("authorized", "n/a")
            if totals:
                add(
                    f"The continuation authorization allowed **{authorized} additional "
                    f"sessions**. The allocation ledger (entered into the local control record "
                    "after the launch; the controller did not write it) records "
                    f"**{totals.get('allocations')} T4 allocations**, of which "
                    f"{totals.get('endpoint_bound')} bound an endpoint. The session ceiling was "
                    f"therefore **exceeded by {ledger['breach']['sessions_over_authorization']}**, "
                    "and the campaign is reported as a genuine bounded experimental limitation "
                    "rather than as an authorized completion."
                )
                add("")
                add("| Allocation | Endpoint | Seconds | Modelled CU | Generations | Outcome |")
                add("| --- | --- | ---: | ---: | ---: | --- |")
                for row in ledger.get("allocations", []):
                    add(
                        f"| `{row['id']}` | {row['endpoint_bound']} | "
                        f"{_fmt(row['elapsed_seconds'], 1)} | {_fmt(row['modeled_cu'], 4)} | "
                        f"{row['generations']} | {row['outcome']} |"
                    )
                add(
                    f"| **total** | | **{_fmt(totals.get('seconds'), 1)}** | "
                    f"**{_fmt(totals.get('modeled_cu'), 4)}** | "
                    f"**{totals.get('generations')}** | |"
                )
                add("")
            else:
                add(
                    f"The continuation authorization allowed **{authorized} additional "
                    "sessions**. Six T4 allocations were performed, so the session ceiling was "
                    "exceeded by 2. The mechanical ledger is not present in this control record."
                )
                add("")
            add(
                "The controller itself recorded 5 continuation sessions; the sixth is the "
                "interactive diagnostic allocation made outside it. The breach has three "
                "controller causes, not a scientific choice: the loop bound restarted at the "
                "original maximum each launch; a non-defect failure (here an unconfirmed "
                "allocation) let the loop allocate the next session; and nothing was recorded "
                "before an allocation request. The first PR #76 repair only subtracted "
                "hard-coded attempt constants, which also omitted the diagnostic allocation. "
                "The audited repair appends and fsyncs every allocation intent to a locked, "
                "durable ledger before the request, derives the allowance from it, and stops "
                "the loop on any failed session. The CU ceiling "
                f"({_fmt((second.get('continuation') or {}).get('modeled_cu'), 4)} of "
                f"{second.get('hard_cap_cu')} modelled) and the wall-clock ceiling "
                f"({_fmt((second.get('continuation') or {}).get('wall_clock_seconds'), 1)} of "
                f"{_fmt(second.get('hard_cap_seconds'), 0)} s recorded by the controller, "
                f"{_fmt(totals.get('seconds'), 1)} s including the interactive diagnostic "
                "allocation) were **not** exceeded."
            )
            add(
                "No further allocation is performed by this work. Any further attempt requires a "
                "new owner authorization naming a fresh session allowance, and it must not be "
                "read as authorized by this report."
            )
            add("")
    add(
        f"Planned: **{analysis['planned_arms']} conditions / "
        f"{analysis['planned_generations']} generations**. "
        f"Completed: **{analysis['completed_arms']} conditions / "
        f"{analysis['completed_generations']} generations**."
    )
    add("")
    if analysis["missing_arms"]:
        add("Missing arms are reported, never imputed:")
        add("")
        for arm in analysis["missing_arms"]:
            add(f"- `{arm}` - not executed")
        add("")
    add("| Arm | Role | Generations | Exact | Acceptable | Structured valid |")
    add("| --- | --- | ---: | ---: | ---: | ---: |")
    conditions = {condition["arm"]: condition for condition in a1_manifest.all_conditions(manifest)}
    for arm, value in analysis["arms"].items():
        role = conditions[arm]["role"]
        summary = value["summary"]
        add(
            f"| `{arm}` | {role} | {value['generations']} | "
            f"{_ci(summary['exact'])} | {_ci(summary['acceptable'])} | "
            f"{_ci(summary['structured_valid'])} |"
        )
    add("")
    add("Estimates are equal-cluster means with 95% percentile cluster-bootstrap intervals.")
    add("")
    add("## 2. Representation effects")
    add("")
    _contrast_table(add, analysis, ("representation_M1_C1", "representation_M0_C1"))
    add("## 3. Untouched versus adapted")
    add("")
    _contrast_table(add, analysis, ("adaptation_op_C1", "adaptation_hist_C1"))
    add("## 4. Native versus constrained decoding")
    add("")
    _contrast_table(add, analysis, ("decoder_M1_op", "decoder_M0_op"))
    add("## 5. Shortcut-learning evidence")
    add("")
    add("| Probe | Generations | Exact | Acceptable | Analysis class | Observation F1 |")
    add("| --- | ---: | ---: | ---: | ---: | ---: |")
    for variant, value in analysis["shortcuts"].items():
        if value is None:
            add(f"| {variant} | 0 | n/a | n/a | n/a | n/a |")
            continue
        add(
            f"| {variant} | {value['generations']} | {_ci(value['exact'])} | "
            f"{_ci(value['acceptable'])} | {_ci(value['analysis_class'])} | "
            f"{_ci(value['observation_f1'])} |"
        )
    add("")
    add("## 6. Counterfactual and compositional findings")
    add("")
    add("Allocation and the per-stratum view of the principal arms:")
    add("")
    add("| Stratum | R-op C1 | R-hist C1 | M0 R-op C1 |")
    add("| --- | ---: | ---: | ---: |")
    principal = ("P-M1-R-op-C1", "P-M1-R-hist-C1", "P-M0-R-op-C1")
    strata = sorted(
        {
            name
            for arm in principal
            if arm in analysis["arms"]
            for name in analysis["arms"][arm]["stratified"]
        }
    )
    for stratum in strata:
        cells = []
        for arm in principal:
            entry = (
                analysis["arms"][arm]["stratified"].get(stratum, {}).get("acceptable")
                if arm in analysis["arms"]
                else None
            )
            cells.append(_ci(entry))
        add(f"| {stratum} | {cells[0]} | {cells[1]} | {cells[2]} |")
    add("")
    add("## 7. Per-field semantic errors")
    add("")
    add("| Arm | Class | Operation | Obs set | Obs F1 | Measure | Relate |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm, value in analysis["arms"].items():
        summary = value["summary"]
        add(
            f"| `{arm}` | {_fmt(summary['analysis_class']['estimate'])} | "
            f"{_fmt(summary['operation']['estimate'])} | "
            f"{_fmt(summary['observation_set_exact']['estimate'])} | "
            f"{_fmt(summary['observation_f1']['estimate'])} | "
            f"{_fmt(summary['measurement_claim_exact']['estimate'])} | "
            f"{_fmt(summary['relationship_claim_exact']['estimate'])} |"
        )
    add("")
    add("## 8. Effect estimates and uncertainty")
    add("")
    add("All paired contrasts, including every diagnostic intervention:")
    add("")
    for name, contrast in analysis["contrasts"].items():
        if contrast is None:
            add(f"- `{name}` - not estimable (missing arm)")
            continue
        if "left" not in contrast:
            add(
                f"- `{name}` - {contrast['verdict']}, estimate "
                f"{_fmt(contrast['estimate'])}, interval {contrast['ci95']}"
            )
            continue
        add(
            f"- `{name}` ({contrast['left']} vs {contrast['right']}): "
            f"{_fmt(contrast['estimate'])} "
            f"[{_fmt(contrast['ci95'][0])}, {_fmt(contrast['ci95'][1])}] - "
            f"**{contrast['verdict']}**; descriptive McNemar "
            f"{contrast['mcnemar']['left_only']} vs {contrast['mcnemar']['right_only']} "
            f"(p = {_fmt(contrast['mcnemar']['p_value'])}, non-confirmatory)."
        )
    add("")
    add(
        "Items inside a cluster share their scenario, so item-level McNemar is descriptive "
        "only. Equivalence is claimed only inside the prespecified "
        f"±{a1_score.EQUIVALENCE_MARGIN} margin."
    )
    add("")
    add("## 9. Hypothesis status")
    add("")
    for name, value in analysis["hypotheses"].items():
        add(f"- **{name}: {value['status']}** - {v3.canonical(value)}")
    add("")
    add("## 10. CPU baselines")
    add("")
    baselines = analysis["baselines"]
    if "rule_based" not in baselines:
        add("CPU baselines were skipped in this run.")
        add("")
        return "\n".join(lines) + "\n"
    rule = baselines["rule_based"]
    add(
        f"Corrected rule-based baseline (model-visible request only): exact "
        f"{_ci(rule['exact'])}, acceptable {_ci(rule['acceptable'])}, analysis class "
        f"{_ci(rule['analysis_class'])}."
    )
    add("")
    audit = baselines.get("auxiliary_audit") or {}
    if audit:
        add("### 10.1 Auxiliary-information correction")
        add("")
        add(
            f"The frozen cases carry an authored `stated_measurement` field that is **not** part "
            f"of the model-visible request (verified: `in_model_visible_request = "
            f"{audit['in_model_visible_request']}`). The earlier rule baseline passed it into "
            f"`rule_action` as a measurement-selection hint, and the restricted-input variants "
            f"received it too, even though those variants are defined to withhold the component "
            f"that names the measurement. The corrected baseline reads no auxiliary field, and "
            f"the difference is mechanical: {audit['differing_cases']} of {audit['cases']} cases "
            f"change action."
        )
        add("")
        if audit["differences"]:
            add("| Case | Historical (with auxiliary hint) | Corrected |")
            add("| --- | --- | --- |")
            for row in audit["differences"]:
                add(f"| `{row['case_id']}` | `{row['historical']}` | `{row['corrected']}` |")
            add("")
        add(
            "The historical CPU result is preserved unchanged in "
            "`reports/a1/cpu-baseline-history-v1.json` and is reported as a separate record. The "
            "corrected result above is the one this report uses for scientific interpretation."
        )
        add("")
    add("| Restricted input | Exact | Acceptable |")
    add("| --- | ---: | ---: |")
    for key, value in baselines["restricted_input"].items():
        add(f"| {key} | {_ci(value['exact'])} | {_ci(value['acceptable'])} |")
    add("")
    conventional = baselines["conventional"]
    if conventional.get("available"):
        add(
            f"Conventional per-field TF-IDF logistic regression (fields: "
            f"{', '.join(conventional['fields'])}): exact "
            f"{_ci(conventional['summary']['exact'])}, analysis class "
            f"{_ci(conventional['summary']['analysis_class'])}."
        )
    else:
        add(f"Conventional baseline unavailable: {conventional.get('reason')}.")
    masked = baselines.get("conventional_identity_masked", {})
    if masked.get("available"):
        add(
            f"Conventional baseline with measurement identity masked: exact "
            f"{_ci(masked['summary']['exact'])}, analysis class "
            f"{_ci(masked['summary']['analysis_class'])}."
        )
    add("")
    add("### 10.2 What the CPU baselines do and do not establish")
    add("")
    exact_rule = rule["exact"]["estimate"]
    exact_conventional = (
        conventional["summary"]["exact"]["estimate"] if conventional.get("available") else None
    )
    add(
        "The rule-based baseline is a fixed keyword map, not a learned system. Its corrected "
        f"exact-action estimate is {_fmt(exact_rule)}, with analysis-class accuracy "
        f"{_fmt(rule['analysis_class']['estimate'])} and observation-reference F1 "
        f"{_fmt(rule['observation_f1']['estimate'])}. Its error is concentrated in observation "
        "selection and claim preservation: the keyword map names the right analysis family far "
        "more often than it binds the analysis to the right observations."
    )
    add("")
    add(
        "**This is not evidence about the language model.** A rule baseline that binds some "
        "observations from question text says nothing about whether observation binding causes "
        "the adapted model's failure. That question is answered only by the model arms, and it is "
        "left unresolved while they are unexecuted."
    )
    add("")
    if exact_conventional is not None:
        masked_accuracy = (
            _fmt(masked["summary"]["analysis_class"]["estimate"])
            if masked.get("available")
            else "n/a"
        )
        add(
            "The conventional per-field classifier is trained on the frozen A0.2 TRAIN split and "
            "evaluated on the A1 cohort. Its exact-action estimate is "
            f"{_fmt(exact_conventional)}. This is expected and is itself a finding about the "
            "transfer problem: A0.2 supervision uses a different synthetic measurement namespace "
            "and a different comparator set, so a bag-of-ngrams model trained on it cannot bind "
            "A1's registry identities. Masking the identity strings raises analysis-class "
            f"accuracy to {masked_accuracy} without improving exact match, which localises the "
            "failure to binding, not to recognising the analysis family."
        )
        add("")
    add(
        "Restricted-input baselines are identical across the three single components "
        f"({_fmt(min(v['exact']['estimate'] for v in baselines['restricted_input'].values()))}), "
        "because each restricted reader returns no action for every case: the rule cannot "
        "propose an action without observation rows, and the question-only projection has none. "
        "The shared value is the cohort's no-action base rate (14 of 48 gold actions are "
        "NONE). These arms are a constant always-abstain predictor, not an information-limited "
        "reader and not a shortcut estimate, so they are not a usable reference for the A2 "
        "shortcut audit as implemented."
    )
    add("")
    add("## 11. Recommended A2 dataset intervention")
    add("")
    add(
        "The recommendation below is derived from the executed CPU evidence and the A0 factual "
        "record only. It does **not** depend on the A1 factorial, which did not execute in any "
        "allocation, and it is explicitly provisional pending a factorial that actually runs. "
        "Because no model-arm result exists, this is a stated research direction, not a "
        "confirmatory finding."
    )
    add("")
    add(
        "1. **Render training in the deployed request form as the primary arm.** The rule-based "
        "baseline shows that analysis-family recognition is comparatively easy "
        f"({_fmt(rule['analysis_class']['estimate'])}) while observation binding is hard "
        f"({_fmt(rule['observation_f1']['estimate'])} observation-reference F1, which scores a "
        "correct no-action prediction as perfect; 0.588 over the 34 actionable cases). That "
        "is a property of a keyword rule, so it "
        "suggests, as a hypothesis for A2, that supervision exercising binding may matter more "
        "than supervision that repeats family labels; no intervention effect has been measured."
    )
    add("")
    add(
        "2. **Make observation selection the primary supervised decision.** At least half of the "
        "training rows should require choosing a subset or a specific pair from 3-6 candidate "
        "observations with distractors of the same and different measurement, so the target "
        "cannot be produced by selecting every matching row."
    )
    add("")
    add(
        "3. **Apply the scoped shortcut audit, not a universal accuracy ceiling.** For every row "
        "whose omitted information is scientifically necessary, report the restricted-input and "
        "full-input pair. Do not require a fixed maximum restricted-input accuracy; require that "
        "the full-input arm beats the restricted arm where the omitted information is necessary, "
        "and report where it does not."
    )
    add("")
    add(
        "4. **Keep the claim axes explicit and separable.** Claim preservation is a distinct "
        "competence from analysis selection, and the empty-`requested_claims` operational form "
        "means it must come from question parsing. Supervise it as its own decision with "
        "contrastive pairs that differ only in the requested claim level."
    )
    add("")
    add("## 12. Recommended A3 training strategy")
    add("")
    add("Provisional. The A1 factorial that would justify this did not execute:")
    add("")
    add(
        "- Train M2 from the untouched base on the corrected A2 data, with the deployed "
        "representation as the primary arm. A continuation from step-510 is not justified while "
        "the representation and shortcut questions remain unresolved, because a continuation "
        "would inherit the same supervision artifacts."
    )
    add("- Report S-hist and S-min with example exposure, optimizer budget and target-token")
    add(
        "  exposure all disclosed; these are not simultaneously matched when target lengths differ."
    )
    add(
        "- Require a matched-budget comparison before attributing any improvement to the data "
        "intervention rather than to more optimization."
    )
    add(
        "- Report both decoders. Do not select on DEV-OOD, and do not treat a decoder's "
        "structural gain as semantic improvement."
    )
    add("")
    add("## 13. Is a stronger-model comparison justified?")
    add("")
    add(
        "**Not yet established.** The registered conditional trigger for a stronger-model probe "
        "is the A1 decision rule, which requires an executed factorial. No model comparison arm "
        "has produced a single generation, so no A1-based justification exists and none is "
        "invented here. Separately, the corrected rule-based baseline reaching an exact-action "
        f"estimate of {_fmt(exact_rule)} shows that the task is not beyond simple methods, which "
        "constrains — but does not settle — a capacity-limited explanation. A stronger-model "
        "comparison remains deferred."
    )
    add("")
    add("## 13a. Established experimental limitation")
    add("")
    add(
        "This campaign did not produce interpretable evidence about why the step-510 model fails. "
        "No generation was ever produced on a GPU. The campaigns failed on infrastructure "
        "defects, and the continuation exceeded its session allowance by 2 (Section 1.3), so no "
        "further attempt was authorized. These are execution failures; they are not evidence "
        "for or against any hypothesis."
    )
    add("")
    add(
        "The honest statement of scientific status is therefore: **the frozen model comparisons "
        "have not executed.** No adaptation, representation, decoder, interaction, "
        "counterfactual-sensitivity or cluster-aware model estimate exists, and none is reported. "
        "The CPU baselines are real executed evidence about a fixed rule system, not about a "
        "language model."
    )
    add("")
    add(
        "**Pre-inference design defect (independent audit).** The frozen design is not "
        "executable as sealed. `a1_representation.render_messages` serialises the raw request "
        "instead of `a02_v3_contract.visible_request`, so none of the 1,332 sealed prompts (and "
        "not the smoke prompt) shows the `observation-N` identifiers that the system prompt "
        "requires the model to copy, that A0.2 training and the deployed path always showed, "
        "and that the C1 grammar and the scorer enumerate. Every observation-binding measure, "
        "and therefore H1, H5, D6 and D7, would be confounded by this. Inference on the v1 seal "
        "is not valid. The v1 seal and digests are preserved unchanged as the original design. "
        "A versioned v2 amendment that renders every request through `visible_request`, "
        "re-seals the digests and states the change must be frozen and reviewed before any "
        "model call. The audit also records, for that review, that R-hist adds authored and "
        "derived fields (`stated_measurement`, precomputed comparability judgments) that R-op "
        "lacks, so H1 as specified estimates a package effect, and that H2 as implemented "
        "cannot be identified: the question-only and objective-only probes cannot cite "
        "observations, so they score zero by construction."
    )
    add("")
    add("## 14. Compute consumption and teardown")
    add("")
    if campaign.get("available"):
        attempts = campaign.get("attempts", [])
        first = next((row for row in attempts if row["record"] == "attempt-1"), None)
        second = next((row for row in attempts if row["record"] == "attempt-2"), None)
        if first is not None:
            add(
                f"**Attempt 1 (historical).** {first['sessions_allocated']} T4 sessions, "
                f"{_fmt(first['elapsed_seconds'], 1)} s wall clock, "
                f"{_fmt(first['modeled_cu'], 4)} CU modelled, exact-target absence verified after "
                f"every session: {first['session_targets_absent']}. This record is preserved "
                "unchanged and is reported separately from the continuation."
            )
            add("")
        if second is not None:
            continuation = second.get("continuation") or {}
            controller_sessions = continuation.get("sessions")
            combined_all = second.get("combined_including_diagnostics") or {}
            add(
                f"**Continuation.** {controller_sessions} controller sessions plus one interactive "
                "diagnostic allocation used only to measure the allocation bound, i.e. **6 T4 "
                f"allocations** in total, {_fmt(continuation.get('wall_clock_seconds'), 1)} s of "
                "controller wall clock, "
                f"{_fmt(continuation.get('modeled_cu'), 4)} CU modelled. Exact-target absence was "
                "verified after every session that bound an endpoint: "
                f"{second['session_targets_absent']}."
            )
            add("")
            add(
                "**Combined totals.** 4 historical sessions plus every allocation in the "
                "mechanical ledger, "
                f"{_fmt(combined_all.get('sessions'), 0)} allocations in total, "
                f"{_fmt(combined_all.get('wall_clock_seconds'), 1)} s of recorded wall clock, "
                f"{_fmt(combined_all.get('modeled_cu'), 4)} CU modelled, "
                f"{combined_all.get('generations')} generations. The displayed balance changed "
                "by 0.01 CU in attempt 1 and by "
                f"{_fmt(second.get('displayed_balance_delta_cu'), 2)} CU in the continuation, at "
                "0.01 CU display resolution; the record does not establish why. The modelled "
                "figure is used as the bound. It records attempt 2 and the diagnostic allocation "
                "at 0.0 CU; the controller's own cost rule would charge them 0.2734 and 0.2014 "
                "CU, giving 2.4439 CU."
            )
            add("")
            allowance = second.get("session_allowance") or {}
            add(
                "**Envelope.** The authorized continuation allowed "
                f"{allowance.get('authorized', 'n/a')} additional sessions at most 11.0 CU and "
                "5 h 55 min. The six T4 allocations exceeded the session ceiling by 2, disclosed "
                "in Section 1.3. The CU ceiling (1.0441 of 11.0 modelled) and the wall-clock "
                "ceiling (692.1 of 21,300 s) were not exceeded."
            )
            add("")
    else:
        add("No campaign control record exists; no GPU session was allocated.")
    add("")
    add("## 15. Manuscript progress")
    add("")
    add(
        "`docs/research/MANUSCRIPT.md` contains the introduction, related work, scientific "
        "environment, A0 historical methodology and results, the A1 design, prospective A2-A5 "
        "sections explicitly labelled as not executed, the discussion, limitations and "
        "reproducibility appendix. Primary sources were verified against publisher or arXiv "
        "records. Section 5 records that the factorial did not execute in any allocation; it is "
        "not presented as an A1 result."
    )
    add("")
    add("## 16. Repository and issue state")
    add("")
    add(
        "All work is on one branch with the issue ID in every commit subject, for one pull "
        "request. Local deterministic QA (ruff, format, mypy strict, repository policy and the "
        "full pytest suite) passes before each push. No new research issue, experiment redesign "
        "or A2/A3 work was started."
    )
    return "\n".join(lines).rstrip("\n") + "\n"


# --------------------------------------------------------------------------- v2 amendment

V2_RECEIPT = ROOT / "projects/action/reports/a1/v2-cpu-smoke-receipt.json"
# RES-774 measured T4 inference on this model and runtime: 192 calls, mean 7.87 s per call,
# 1,594 s run phase and 1,807 s session; the observed T4 rate was 1.24-1.25 CU/h.
RES774_SECONDS_PER_CALL = 7.87
RES774_P95_SECONDS_PER_CALL = 9.14
OBSERVED_RATE_CU_PER_HOUR = 1.25
CEILING_RATE_CU_PER_HOUR = 1.65
SESSION_OVERHEAD_SECONDS = 1300  # bootstrap, download, five model loads, smoke, fetch, teardown


def v2_compute_estimate(calls: int, m0_calls: int) -> dict[str, float]:
    """Expected and conservative T4 cost of the sealed v2 order, from RES-774 measurements.

    Conservative: M1 calls at the RES-774 95th percentile, M0 calls at the 128-token cap (decode
    time scaled from RES-774's 60.2 mean generated tokens).
    """
    expected = calls * RES774_SECONDS_PER_CALL + SESSION_OVERHEAD_SECONDS
    capped = RES774_SECONDS_PER_CALL * 128 / 60.2
    conservative = (
        (calls - m0_calls) * RES774_P95_SECONDS_PER_CALL
        + m0_calls * capped
        + SESSION_OVERHEAD_SECONDS
    )

    def cu(seconds: float, rate: float) -> float:
        return round(seconds / 3600 * rate + 0.20, 2)

    return {
        "expected_hours": round(expected / 3600, 2),
        "expected_cu_observed_rate": cu(expected, OBSERVED_RATE_CU_PER_HOUR),
        "expected_cu_ceiling_rate": cu(expected, CEILING_RATE_CU_PER_HOUR),
        "conservative_hours": round(conservative / 3600, 2),
        "conservative_cu_observed_rate": cu(conservative, OBSERVED_RATE_CU_PER_HOUR),
        "conservative_cu_ceiling_rate": cu(conservative, CEILING_RATE_CU_PER_HOUR),
    }


def _v2_section(add: Any) -> None:
    from projects.action.evaluation import a1_v2_score
    from projects.action.operations import a1_v2

    sealed = a1_v2.load_manifest()
    plan = a1_v2_score.load_plan()
    receipt = v3.json_object(V2_RECEIPT.read_text(encoding="utf-8"))
    conditions = [*sealed["conditions"], *sealed["retrospective"]["conditions"]]
    add("## 0. A1 v2 amendment (prospective, frozen, not executed)")
    add("")
    add(
        "**v1 is not valid for inference.** Its renderer serialised the raw request, so none of "
        "the 1,332 sealed v1 prompts showed the model the `observation-N` identifiers that the "
        "system prompt, the C1 grammar and the scorer require. A0.2 training, the deployed path "
        "and RES-774 all showed them. The v1 seal, renderers and execution records are preserved "
        "unchanged. No v1 or v2 evaluation generation exists."
    )
    add("")
    add(
        f"The v2 call manifest (`call-manifest-v2.json`, sha256 "
        f"`{v3.sha256(a1_v2.SEAL_PATH.read_bytes())}`) and the analysis plan "
        f"(`analysis-plan-v2.json`, sha256 `{v3.sha256(a1_v2.PLAN_PATH.read_bytes())}`) were "
        "frozen before any v2 model call. Every target prompt is rendered through the canonical "
        "V3 renderer and is checked to show exactly the identifiers the decoder and scorer accept."
    )
    add("")
    add("### 0.1 Exact v2 manifest")
    add("")
    add("| Arm | Role | Model | Representation | Decoder | System | Shots | Calls |")
    add("| --- | --- | --- | --- | --- | --- | --- | ---: |")
    for entry in conditions:
        add(
            f"| `{entry['arm']}` | {entry['role']} | {entry['model']} | "
            f"`{entry['representation']}` | {entry['decoder']} | {entry['system']} | "
            f"{entry['fewshot']} | {len(entry['items'])} |"
        )
    total = sum(len(entry["items"]) for entry in conditions)
    add(f"| **total** | | | | | | | **{total}** |")
    add("")
    proof = sealed["information_equivalence"]
    reference = sealed["probe_reference"]
    add(
        f"Amended call count: v1 sealed 1,332; v2 seals {total}. The principal factorial (384) "
        f"and D1-D5 (336) are unchanged in size. D8 (48) separates the enriched v1 history "
        f"content from H1. D7 grows from 420 to {total - 384 - 384 - 192}: matched full-input "
        f"controls on M1 and M0 and an intent-swap counterfactual on both models are added; the "
        f"separate objective-only probe is folded into question-only, which carries both intent "
        f"texts. D6 is unchanged (192). The 48-case "
        f"cohort is reused unchanged. `R-hist-eq` inverts to `R-op` on {proof['invertible']} of "
        f"{proof['cases']} cases; the v1 history differs from it on "
        f"{proof['e_hist_measurement_differs']} cases through the authored stated measurement. "
        f"{reference['swap_excluded_no_donor']} single-observation held-out items have no "
        f"admissible swap donor and are excluded from the swap arms only."
    )
    add("")
    add("### 0.2 Scientific comparison matrix")
    add("")
    add("| Hypothesis | Decisive contrast | Required evidence | Never decides it |")
    add("| --- | --- | --- | --- |")
    h1 = plan["hypotheses"]["H1"]
    h2 = plan["hypotheses"]["H2"]
    h5 = plan["hypotheses"]["H5"]
    add(
        f"| H1 representation | `{h1['primary'][0]}` - `{h1['primary'][1]}` (acceptable) | "
        f"LB > 0, point >= {plan['substantive_effect']:.2f}, and the S-corrected contrast "
        f"`{h1['robustness'][0]}` - `{h1['robustness'][1]}` > 0 | D8 enriched history "
        f"(semantic assistance), M0 contrast |"
    )
    add(
        f"| H2 shortcut | intent sensitivity `{h2['swap'][0]}` vs `{h2['swap'][1]}`; "
        f"`{h2['observations_only']}` class accuracy minus the majority rate "
        f"{reference['majority_class_rate']:.3f} | full-input class LB above the majority rate; "
        f"sensitivity UB < {plan['intent_sensitivity_floor']:.2f} and excess LB > 0 | "
        f"observation ids or exact action on probes without observations |"
    )
    add(
        f"| H5 decoder | structural `{h5['structural'][0]}` - `{h5['structural'][1]}`; "
        f"semantic (structure-independent) on the same pair | a structural gain first; "
        f"semantic CI inside +/-{plan['equivalence_margin']:.2f} or UB <= 0 | a floor or "
        f"ceiling read as equivalence |"
    )
    add("")
    add(
        "Decisions use only COMPLETE arms with exact frozen case coverage, after the final scorer "
        "has verified every chain, the frozen model identity, termination and the prompt and "
        "request digests. A degenerate (zero-width) bootstrap interval is judged from the exact "
        "cluster values."
    )
    add("")
    add("### 0.3 Development-only CPU smoke (actual inference)")
    add("")
    add(
        "Four development-only generations on the sealed v2 smoke prompt, real SmolLM3-3B "
        "weights, the real step-510 PEFT adapter and both decoders, on a local CPU. Disclosed "
        f"deviation: torch `{receipt['deviation']['installed']}` instead of the pinned "
        f"`{receipt['deviation']['runtime_torch_expected']}` build label. Not an A1 observation."
    )
    add("")
    add("| Model | Decoder | Termination | Tokens | Seconds | Parse | Cited ids |")
    add("| --- | --- | --- | ---: | ---: | --- | --- |")
    for row in receipt["receipts"]:
        cited = ", ".join(row["cited_ids"] or [])
        add(
            f"| {row['model']} | {row['decoder']} | {row['termination']} | {row['n_tokens']} | "
            f"{row['seconds']:.1f} | {row['parse_status']} | {cited} |"
        )
    add("")
    resources = receipt["resources"]
    parity = receipt["d6_parity"]
    add(
        f"Visible ids: {', '.join(receipt['visible_ids'])}. Distinct outputs: "
        f"{receipt['distinct_outputs']}; adapter state checks: {receipt['adapter_checks']}, "
        f"restored: {receipt['adapter_state_after']}. Model load {resources['setup_seconds']} s, "
        f"mean {resources['mean_seconds_per_call']:.1f} s per call, peak RSS "
        f"{resources['peak_rss_kbytes'] / 1e6:.1f} GB, wall clock {resources['wall_clock']}."
    )
    add("")
    add(
        f"D6 parity (tokenizer level): {parity['rendered_prompt_digest_equal_res774']} of "
        f"{parity['items']} v2 D6 prompts reproduce the rendered-prompt digest of every RES-774 "
        f"receipt, and {parity['messages_equal_deployed_builder']} equal the deployed message "
        f"builder. Every v2 prompt is within the {receipt['prompt_tokens']['bound']}-token bound "
        f"(maximum {receipt['prompt_tokens']['max']} over {receipt['prompt_tokens']['items']} "
        "prompts)."
    )
    add("")
    m0_calls = sum(len(entry["items"]) for entry in conditions if entry["model"] == "M0")
    estimate = v2_compute_estimate(total, m0_calls)
    add("### 0.4 Compute estimate for the actual experiment")
    add("")
    add(
        f"From RES-774's measured T4 inference ({RES774_SECONDS_PER_CALL} s mean and "
        f"{RES774_P95_SECONDS_PER_CALL} s 95th percentile per call, same model, adapter, runtime "
        f"and prompt size): {total} calls take about {estimate['expected_hours']} h including "
        f"{SESSION_OVERHEAD_SECONDS} s of session overhead, i.e. "
        f"{estimate['expected_cu_observed_rate']} CU at the observed "
        f"{OBSERVED_RATE_CU_PER_HOUR} CU/h or {estimate['expected_cu_ceiling_rate']} CU at the "
        f"{CEILING_RATE_CU_PER_HOUR} CU/h ceiling. Conservatively ({m0_calls} M0 calls at the "
        f"128-token cap, M1 calls at the 95th percentile): {estimate['conservative_hours']} h, "
        f"{estimate['conservative_cu_observed_rate']}-{estimate['conservative_cu_ceiling_rate']} "
        "CU. No GPU allocation is authorized by this report."
    )
    add("")
    stage_path = a1_v2.SEAL_PATH.with_name("principal-stage-v1.json")
    stage_bytes = stage_path.read_bytes()
    stage = v3.json_object(stage_bytes.decode())
    principal = [entry for entry in conditions if entry["role"] == stage["role"]]
    smoke = a1_v2.smoke_work()["conditions"]
    calls = sum(len(entry["items"]) for entry in principal) + len(smoke)
    m0_calls = sum(len(entry["items"]) for entry in principal if entry["model"] == "M0")
    m0_calls += sum(entry["model"] == "M0" for entry in smoke)
    estimate = v2_compute_estimate(calls, m0_calls)
    add("### 0.5 Prospective principal stage (v1)")
    add("")
    add(
        f"`principal-stage-v1.json` (SHA-256 `{v3.sha256(stage_bytes)}`) selects "
        f"{stage['smoke_calls']} development smoke generations followed by "
        f"{stage['calls']} principal calls across {len(principal)} arms. It binds the frozen v2 "
        "call manifest, v2 analysis plan and smoke input. The prospective analysis amendment in "
        "the stage manifest governs first-stage inference. The preceding v2 sections record the "
        "historical protocol."
    )
    add("")
    add(stage["analysis"]["H1"])
    add("")
    add(stage["analysis"]["H2"])
    add("A later H2 evaluation requires a reviewed swap design and fresh authorization.")
    add("")
    add(
        "The principal factorial estimates adaptation, representation and decoder effects and "
        "their interactions on matched cases with equal cluster weights. H5 compares structural "
        "validity and format-tolerant action accuracy on the same case pairs. Both estimates "
        "require verified generations."
    )
    add("")
    add(
        f"Based on RES-774's measured timing, the {calls}-generation stage is estimated at "
        f"{estimate['expected_hours']} hours and {estimate['expected_cu_ceiling_rate']} CU at "
        f"the ceiling rate, or {estimate['conservative_hours']} hours and "
        f"{estimate['conservative_cu_ceiling_rate']} CU conservatively. The proposed envelope "
        "is one T4 allocation up to 6,900 seconds and 3.4 CU. Actual stage timing remains "
        "unmeasured. A fresh owner authorization is required."
    )
    add("")


def _contrast_table(add: Any, analysis: dict[str, Any], names: tuple[str, ...]) -> None:
    add("| Contrast | Estimate | 95% interval | Verdict |")
    add("| --- | ---: | --- | --- |")
    for name in names:
        contrast = analysis["contrasts"].get(name)
        if contrast is None:
            add(f"| `{name}` | n/a | n/a | not estimable |")
            continue
        add(
            f"| `{name}` | {_fmt(contrast['estimate'])} | "
            f"[{_fmt(contrast['ci95'][0])}, {_fmt(contrast['ci95'][1])}] | "
            f"{contrast['verdict']} |"
        )
    add("")


def write(analysis: dict[str, Any]) -> Path:
    ANALYSIS.parent.mkdir(parents=True, exist_ok=True)
    ANALYSIS.write_text(v3.canonical(analysis) + "\n", encoding="utf-8")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(render(analysis), encoding="utf-8")
    return REPORT


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-baselines", action="store_true", help="skip the CPU baselines")
    args = parser.parse_args()
    if args.no_baselines:
        global _baselines
        _baselines = lambda: {"skipped": True}  # noqa: E731
    analysis = analyse()
    path = write(analysis)
    print(
        json.dumps(
            {
                "report": str(path),
                "completed_arms": analysis["completed_arms"],
                "completed_generations": analysis["completed_generations"],
                "missing_arms": analysis["missing_arms"],
                "hypotheses": {k: v["status"] for k, v in analysis["hypotheses"].items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
