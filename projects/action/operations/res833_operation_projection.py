"""Closed S-min operation projection for canonical, admitted V3 gold actions."""

from __future__ import annotations

from typing import Any

from projects.action.contracts import a02_v3_contract as v3


def project_s_hist(raw_action: str, visible_ids: list[str], *, admitted: bool) -> dict[str, Any]:
    """Parse the actual S-hist wire action and remove its mechanically derivable operation."""
    if admitted is not True:
        raise ValueError("S-min projection requires independently admitted gold")
    action = v3.normalize_action(v3.parse_action(raw_action, visible_ids))
    projection = {key: value for key, value in action.items() if key != "operation"}
    if expand_s_min(projection, visible_ids) != action:
        raise ValueError("S-hist operation is inconsistent")
    return projection


def expand_s_min(projection: object, visible_ids: list[str]) -> dict[str, Any]:
    """Reconstruct the unique V3 action, rejecting fields outside the S-min projection."""
    if not isinstance(projection, dict) or set(projection) != {
        "analysis_class",
        "observation_ids",
        "target_claims",
    }:
        raise ValueError("S-min projection fields differ")
    action = v3.validate_arguments({**projection, "operation": v3.NONE}, visible_ids)
    if projection["analysis_class"] == v3.NONE:
        if projection["observation_ids"] or any(projection["target_claims"].values()):
            raise ValueError("NONE projection must be the complete empty action")
    action["operation"] = v3.operation_for(action["analysis_class"], len(action["observation_ids"]))
    return v3.normalize_action(action)
