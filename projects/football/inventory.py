"""Asset-to-capability map and V2 coverage matrix for RES-1084.

Derives every registered-operation count and disposition directly from the live RES-71
qualification inventory and Action V3 / Reason tool surfaces. No capability is invented or
silently narrowed.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import Any

from dynamislm.analysis import AnalysisClass
from dynamislm.qualification.contracts import OperationDisposition
from dynamislm.qualification.inventory import (
    build_coverage_matrix,
    build_registered_operation_inventory,
    build_unresolved_computation_inventory,
)
from projects.action.contracts import a02_v3_contract as v3
from projects.harness import charter as harness_charter
from projects.reason import inference_tools as reason_tools

TWELVE_TEST_FAMILIES: tuple[tuple[str, str], ...] = (
    ("cmj", "Countermovement Jump (CMJ)"),
    ("dj", "Drop Jump (DJ)"),
    ("imtp", "Isometric Mid-Thigh Pull (IMTP)"),
    ("squat_vbt", "Squat / Squat Velocity-Based Testing"),
    ("bench_vbt", "Bench Press / Bench Press Velocity-Based Testing"),
    ("bench_press_throw", "Bench Press Throw"),
    ("medicine_ball_throw", "Medicine-Ball Throw Testing"),
    ("short_linear_sprint", "Short Linear Sprint / Acceleration Testing"),
    ("max_sprint_velocity", "Maximum Sprint Velocity / High-Speed Sprint Testing"),
    ("cod_505", "505 Change-of-Direction Testing"),
    ("ift_30_15", "30-15 Intermittent Fitness Test"),
    ("rsa", "Repeated-Sprint Testing / RSA"),
)

# Maps each V2 test family key to keywords matched against RES-71 inventory scientific_family/id.
_FAMILY_MATCHERS: dict[str, tuple[str, ...]] = {
    "cmj": ("cmj", "countermovement"),
    "dj": ("drop-jump", "drop jump", "dj"),
    "imtp": ("imtp", "isometric"),
    "squat_vbt": ("squat",),
    "bench_vbt": ("bench-press-", "bench press"),
    "bench_press_throw": ("bench-press-throw", "bench press throw", "bpt"),
    "medicine_ball_throw": ("medicine-ball", "medicine ball", "mbt"),
    "short_linear_sprint": ("sprint", "acceleration", "10m", "20m", "30m", "short-sprint"),
    "max_sprint_velocity": ("max-velocity", "maximum-sprint", "flying", "mss", "max_sprint"),
    "cod_505": ("505", "cod", "change-of-direction"),
    "ift_30_15": ("30-15", "30_15", "ift", "vift"),
    "rsa": ("rsa", "repeated-sprint"),
}

# Action V3 runtime currently dispatches only SCALAR_ABSOLUTE_CHANGE via RES-69.
ACTION_V3_DISPATCHABLE_OPERATIONS: tuple[str, ...] = (
    "dynamislm:registered-operation:longitudinal-absolute-change-v1@1.0.0",
)

# Reason inference_tools exposes bounded scalar calculate + RES-69 absolute change.
REASON_EXPOSED_OPERATIONS: tuple[str, ...] = (
    "calculate",
    "dynamislm:registered-operation:longitudinal-absolute-change-v1@1.0.0",
)


def _matches_family(text: str, key: str) -> bool:
    lowered = text.lower()
    if key == "bench_vbt":
        return "bench-press" in lowered and "throw" not in lowered and "bpt" not in lowered
    if key == "bench_press_throw":
        return "throw" in lowered and ("bench" in lowered or "bpt" in lowered)
    return any(token in lowered for token in _FAMILY_MATCHERS[key])


def build_inventory() -> dict[str, Any]:
    """Build the live asset-to-capability map and V2 coverage matrix."""
    operations = build_registered_operation_inventory()
    coverage_rows = build_coverage_matrix()
    unresolved = build_unresolved_computation_inventory()

    disposition_counts = Counter(entry.disposition.value for entry in operations)
    exposed_set = set(v3.EXPOSED_OPERATIONS)
    dispatchable_set = set(ACTION_V3_DISPATCHABLE_OPERATIONS)

    domain_rows: list[dict[str, Any]] = []
    for row in coverage_rows:
        row_ops = [op for op in operations if op.operation_id in set(row.registered_operations)]
        implemented_ids = sorted(
            op.operation_id for op in row_ops if op.disposition is OperationDisposition.IMPLEMENTED
        )
        non_impl_ids = sorted(
            f"{op.operation_id} ({op.disposition.value})"
            for op in row_ops
            if op.disposition is not OperationDisposition.IMPLEMENTED
        )
        domain_rows.append(
            {
                "domain": row.domain,
                "status": row.status.value,
                "supported_and_model_exposed": sorted(set(implemented_ids) & exposed_set),
                "supported_and_action_dispatchable": sorted(
                    set(implemented_ids) & dispatchable_set
                ),
                "supported_engine_not_model_exposed": sorted(set(implemented_ids) - exposed_set),
                "explicitly_uncomputed_or_refused": [
                    *non_impl_ids,
                    *sorted(row.unresolved_capabilities),
                ],
                "provenance_boundary": row.provenance_boundary,
                "comparability_boundary": row.comparability_boundary,
            }
        )

    family_rows: list[dict[str, Any]] = []
    for key, label in TWELVE_TEST_FAMILIES:
        matched_ops = [
            op
            for op in operations
            if _matches_family(f"{op.operation_id} {op.label} {op.scientific_family}", key)
        ]
        matched_unresolved = [
            item for item in unresolved if _matches_family(f"{item.capability} {item.reason}", key)
        ]
        impl = sorted(
            op.operation_id
            for op in matched_ops
            if op.disposition is OperationDisposition.IMPLEMENTED
        )
        non_impl = sorted(
            f"{op.operation_id} ({op.disposition.value})"
            for op in matched_ops
            if op.disposition is not OperationDisposition.IMPLEMENTED
        )
        family_rows.append(
            {
                "family_key": key,
                "label": label,
                "supported_and_model_exposed": sorted(set(impl) & exposed_set),
                "supported_engine_not_model_exposed": sorted(set(impl) - exposed_set),
                "explicitly_uncomputed_or_refused": [
                    *non_impl,
                    *sorted(
                        f"{item.capability} ({item.disposition.value})"
                        for item in matched_unresolved
                    ),
                ],
                "implemented_count": len(impl),
                "unresolved_or_non_implemented_count": len(non_impl) + len(matched_unresolved),
            }
        )

    return {
        "schema": "RES1084-CAPABILITY-INVENTORY-1",
        "constitution_version": "2.0.0",
        "res71_counts": dict(sorted(disposition_counts.items())),
        "total_registered_operations": len(operations),
        "total_unresolved_capabilities": len(unresolved),
        "v2_domains": [
            "performance_testing",
            "external_load_exposure",
            "longitudinal_football_context",
        ],
        "action_v3": {
            "tool_name": v3.TOOL_NAME,
            "exposed_operations": list(v3.EXPOSED_OPERATIONS),
            "dispatchable_operations": list(ACTION_V3_DISPATCHABLE_OPERATIONS),
            "analysis_classes": [cls.value for cls in AnalysisClass],
            "note": (
                "V3 schema exposes four operation IDs; scripts/a03_scientific_admission.py "
                "currently executes only SCALAR_ABSOLUTE_CHANGE via RES-69."
            ),
        },
        "reason_tools": {
            "module": reason_tools.__name__,
            "exposed_operations": list(REASON_EXPOSED_OPERATIONS),
            "note": (
                "C06 bounded execution supports typed scalar expression evaluation ('calculate') "
                "and RES-69 absolute change when authorized."
            ),
        },
        "reused_assets": {
            "constitution_and_engine": "RES-59..64, RES-69..71 (src/dynamislm/)",
            "action_contract_and_admission": (
                "projects/action/contracts/a02_v3_contract.py, scripts/a03_scientific_admission.py"
            ),
            "reason_tools": "projects/reason/inference_tools.py",
            "science_eval_and_retention": (
                "projects/science/benchmark.py, scoring_v2.py, endpoints.py, quantities.py, "
                "retention.py, b3_worker.py"
            ),
            "harness": f"{harness_charter.__name__} (DYNAMISLM-CHARTER-1)",
            "skills": "skills/ (14 operational skills)",
            "res683_inspection": (
                "RES-683 (DynamisBench-Soccer) is in Backlog with no implemented code and "
                "includes V2 non-goals (academy PHV maturation, injury surveillance); "
                "no dependency or duplication."
            ),
        },
        "coverage_matrix": domain_rows,
        "test_families": family_rows,
    }


def render_inventory_markdown(inv: Mapping[str, Any]) -> str:
    """Render the live asset-to-capability inventory as concise Markdown."""
    counts = inv["res71_counts"]
    lines = [
        "# RES-1084 Asset-to-Capability Map & V2 Coverage Matrix",
        "",
        f"- Constitution: `{inv['constitution_version']}`",
        f"- RES-71 registered operations: **{inv['total_registered_operations']}** "
        f"({', '.join(f'{k}={v}' for k, v in counts.items())})",
        f"- RES-71 unresolved/refusal entries: **{inv['total_unresolved_capabilities']}**",
        f"- Action V3 exposed: **{len(inv['action_v3']['exposed_operations'])}**; "
        f"dispatchable: **{len(inv['action_v3']['dispatchable_operations'])}**",
        f"- RES-683 note: {inv['reused_assets']['res683_inspection']}",
        "",
        "## V2 Domain Coverage Matrix (from RES-71)",
        "",
        "| Domain | Status | Model-Exposed | Engine-Only | Uncomputed/Refused |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in inv["coverage_matrix"]:
        lines.append(
            f"| {row['domain']} | `{row['status']}` | "
            f"{len(row['supported_and_model_exposed'])} | "
            f"{len(row['supported_engine_not_model_exposed'])} | "
            f"{len(row['explicitly_uncomputed_or_refused'])} |"
        )
    lines.extend(
        [
            "",
            "## Twelve Fixed Performance-Testing Families",
            "",
            "| Family | Implemented (Engine) | Model-Exposed | Uncomputed/Deferred/Refused |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for row in inv["test_families"]:
        lines.append(
            f"| {row['label']} | {row['implemented_count']} | "
            f"{len(row['supported_and_model_exposed'])} | "
            f"{row['unresolved_or_non_implemented_count']} |"
        )
    lines.append("")
    return "\n".join(lines)
