---
name: dynamislm-provenance
description: Preserve source-to-result lineage, exact bytes and split lineage. Use when acquiring, extracting, transforming, splitting or reprocessing data, building corpora, or storing experiment evidence.
---

# Provenance

## Authority

- [MEASUREMENT_DATA_PROVENANCE_V1.md](../../docs/architecture/MEASUREMENT_DATA_PROVENANCE_V1.md)
- [TRAINING_ADMISSION.md](../../docs/operations/TRAINING_ADMISSION.md) for training bytes

## Rules

- Raw bytes and past results are never overwritten. A new method makes a new result.
- Record the source digest, method version, parameters, software version and output digest.
- Computational lineage and metrological traceability are different things.
- A split separates lineages, not rows: publications that share a study, and engine problems that share a wording, belong to one role.
- Read roles from the pinned split manifest. Never rename a role to get a test set.
- Raw empirical data, corpora, weights and run evidence stay outside Git and outside every worktree.

## Procedure

1. Hash the input before reading it. Refuse a digest that differs from the manifest.
2. Version the transformation. Keep the old one while anything sealed replays through it, as `b2_raw.passages` and `passages_v2` do.
3. Write outputs with `projects.harness.ledger.publish`, which refuses to change existing bytes.
4. Check roles with `fact_records.check_lineage_isolation`, and list lineages in the charter's `data` entries.
5. State the licence of each source and exclude third-party material inside it.

## Verify

```bash
uv run pytest -q tests/test_res1029_split.py tests/test_res1048_phase_b.py
uv run python scripts/repository_policy.py
```

## If it fails

A digest mismatch stops the work. Find which side changed. Never update the expected digest to continue.

## Example

Table extraction improves. Add `passages_v2`, re-measure supply, and leave the v1 passages and the frozen split unchanged.
