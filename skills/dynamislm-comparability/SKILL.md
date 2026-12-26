---
name: dynamislm-comparability
description: Decide whether two measurements may be compared, pooled or converted for a given claim. Use when work combines sessions, devices, protocols, methods, software versions or sources, including rows built from several studies.
---

# Comparability

## Authority

- [MEASUREMENT_DATA_PROVENANCE_V1.md](../../docs/architecture/MEASUREMENT_DATA_PROVENANCE_V1.md), sections on comparability
- `dynamislm.comparability` and the `comparability.py` module of each test family

## Rules

- The same label is not the same identity. The same unit is not the same measurand.
- High correlation is not agreement.
- Comparability belongs to a claim. Two values can support one claim together and not another.
- The states are `COMPARABLE`, `COMPARABLE_WITH_CONDITIONS`, `REQUIRES_TRANSFORMATION`, `BRIDGE_VALIDATION_REQUIRED`, `NOT_COMPARABLE` and `INSUFFICIENT_INFORMATION`.

## Procedure

1. State the claim, then list both identities: measurand, protocol, device, method, software and population.
2. Call the registered comparison for the family. A rule returns the verdict; a model never does.
3. Without a rule or a required field, return `INSUFFICIENT_INFORMATION` with the missing fields.
4. A transformation needs a registered conversion. Requesting one is not a verdict.
5. Keep each value describable on its own when the comparison is refused.

## Verify

```bash
uv run pytest -q tests/test_res70_bridges.py tests/test_res70_comparability.py
```

## If it fails

Do not widen a rule to make a dataset usable. Report the missing bridge and use `dynamislm-evidence-decision` if a new rule is justified.

## Example

Two jump heights come from different processing methods with no calibration. The change between them is refused, and both heights are still reported with their methods.
