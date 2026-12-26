---
name: dynamislm-measurement-model
description: Model observations, identities, results and context as separate typed objects. Use when adding or changing measurement schemas, registries, ingestion, processing outputs or their serialization.
---

# Measurement model

## Authority

[MEASUREMENT_DATA_PROVENANCE_V1.md](../../docs/architecture/MEASUREMENT_DATA_PROVENANCE_V1.md), under the V2 constitution.

## Rules

```text
ScientificMeasurementObservation
    = ObservationContext + MeasurementIdentity + MeasurementResult + Provenance
```

- Identity says what was measured and how. It never holds the value.
- Context holds athlete, session, trial, time, population and environment.
- Result holds the value with its unit, quality and uncertainty.
- Where a value came from (direct, derived, model) and what it represents (performance, latent, physiological) are two independent axes.
- An instrument reading has uncertainty. It is not ground truth.
- Serialization V3 and historical hashes stay fixed.

## Procedure

1. Search the test family's `registry.py` and `identity.py` under `src/dynamislm/measurement` before adding an identity.
2. Give a different protocol, device, estimator or metric definition its own identity and version.
3. Put each new field in the one object that owns it. Add it only for a present use.
4. Keep nested objects immutable.
5. Add construction, immutability, round-trip and boundary tests.

## Verify

```bash
uv run pytest -q tests/test_kernel.py tests/test_res70_models.py
```

## If it fails

A changed historical hash means that the change is wrong, not the expected value. Add a new version beside the old one.

## Example

Jump height from flight time and from takeoff velocity share a label and a unit. They are two identities with two estimators.
