---
name: dynamislm-research-audit
description: Review a study, corpus or research change independently and reproduce its claims. Use when asked to audit results, investigate why an experiment failed, check a report against its evidence, or review a research PR.
---

# Research audit

## Authority

The retained evidence, the exact commit and the charter. A report, an issue comment or an earlier review is a claim to check.

## Rules

- Review work that you did not write.
- Separate four kinds of statement: reproduced defect, observed limitation, plausible hypothesis, unknown.
- Two things that moved together do not show a cause. Loss, reply length and AI reviews have all misled this project.
- Closed results stay closed. A better method applies to the next study and does not rescore the last one.

## Procedure

1. Fix the commit and the evidence digests. Replay the decision: `Run.open(directory, digest).replay(analyse)`.
2. List the claims in the report. For each, find the artifact and recompute the number.
3. Attack the result: contaminated lineages, unequal prompts or random streams, unfinished replies, judge calibration, clusters counted as rows, skipped updates, missing slots.
4. Reproduce each suspected defect with the smallest CPU example. Without a reproduction, call it a hypothesis.
5. Break a copy of a valid input on purpose. A check that still passes is a finding.
6. Report each finding with severity, file and line, the failing input and the smallest repair. Say what you could not check.

## Verify

```bash
uv run pytest -q tests/test_res1048_forensic_reproductions.py tests/test_res1048_harness.py
```

## If it fails

If evidence is missing, the claim is unverifiable. That is a result to report, not a gap to fill by assumption.

## Example

A pilot reports 27 of 48 rows accepted. Reading them again finds 13 disputed, and the reviewer had missed planted unit errors. The finding is about the reviewer's calibration. Whether a student could learn from good rows is still unknown.
