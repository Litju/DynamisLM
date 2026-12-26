---
name: dynamislm-eval
description: Measure model behaviour with matched arms, calibrated judges and honest uncertainty. Use when building test items, scoring replies, calibrating reviewers, comparing models or stating a capability.
---

# Evaluation

## Authority

- [REASONING_CLAIMS_EVALUATION_V1.md](../../docs/architecture/REASONING_CLAIMS_EVALUATION_V1.md)
- The current study's charter, which owns its metrics and gates

## Rules

- Compare arms on identical prompts, from identical random streams, in the same campaign.
- The independent unit is the concept or source group, not the row.
- Report severe scientific errors separately. They do not average out.
- A judge is an instrument. Calibrate it on fresh planted errors before it grades anything.
- Disputed grades are bounds. Without human-graded replies, a corrected rate is unavailable.
- An exposed benchmark supports development, not qualification.

## Procedure

1. Grade mechanically first: `endpoints.check` for values, units and the stated final answer, `quantities.equations_strict` for equations.
2. Draw controls with `scoring_v2.controls(bank, charter_digest, per_kind=n)`. Read them once: a mechanical reversal can be mild.
3. Give judges `scoring_v2.blind(...)` and `b3_run.judge_packets(...)` only. Neither shows the arm.
4. Gate each judge with `scoring_v2.calibrate`. An undecided control counts as an error.
5. Index each judge's grades with `reply_grades`, which accepts only the calibrated judge, then combine at least two judges with `outcome_bounds`.
6. Estimate with `projects.harness.stats.factorial` or `cluster_bootstrap`.

## Verify

```bash
uv run pytest -q tests/test_res1048_evaluation.py tests/test_res1027_science_benchmark.py
```

## If it fails

A judge that fails calibration makes the comparison inconclusive. Do not lower the gate, reuse the controls or grade first and calibrate later. Draw new controls and use another judge.

## Example

A judge passes the old controls and misses every wrong unit. The new controls contain wrong units, so its severe-error sensitivity is 0 and its grades are not used.
