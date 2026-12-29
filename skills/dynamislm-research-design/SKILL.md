---
name: dynamislm-research-design
description: Turn a research question into a frozen, falsifiable experiment charter. Use before proposing any training, inference campaign, ablation or model comparison, and when choosing arms, controls, metrics, sample size, budget or stopping rules.
---

# Research design

## Authority

- [PROGRAM.md](../../docs/research/PROGRAM.md) for sequence and closed results
- [RESEARCH-METHODOLOGY.md](../../docs/research/RES-1048/RESEARCH-METHODOLOGY.md) for the reasoning behind these rules

## Inputs

The question, what is already known (including negative results), the available lineages, and the compute that the owner might authorize.

## Procedure

1. Write one hypothesis that the primary metric can contradict. Write what an unfavourable result would mean and what it would stop. If both outcomes lead to the same next step, do not run it.
2. Choose arms that isolate one change. For adaptation, use the matched two-by-two: base or adapted, closed book or with evidence.
3. Add a control that shows the recipe can learn at all, such as taught problems in new wording, and one that shows harm, such as retention prompts.
4. Count independent clusters. Derive counts from verified supply and do not assume them. Fewer than five clusters give no interval.
5. Choose the primary metric, the smallest effect that matters, and the severe-error rule.
6. State how each kind of missing evidence is handled before any output exists: a model failure stays in the denominator, an engineering failure is inconclusive. A baseline that was already wrong cannot veto an adapter.
7. Write ordered decision rules: vetoes, judge failure, harm, favourable, no effect. A missing metric must end as inconclusive. A loss can never support a favourable decision.
8. Set the budget and the stages. Put the cheapest stage that can stop the study first.
9. Fill in the charter and clear its blockers.

## Commands

```bash
uv run python -m projects.harness template > draft.json
uv run python -m projects.harness bind projects.science.b3_worker
uv run python -m projects.harness check draft.json
```

`check` prints the charter's digest and each blocker with the action that clears it. Science B3 builds its charter with `projects.science.b3_run.charter`.

## Prospective checks

Before adaptation, cross nuisance cues with authority labels, check the foundation on separate calibration cases and stop on an uninformative floor. Freeze matched exposure, independent family precision, critical probes, paired noninferiority margin and severe guardrails. Use retained checkpoints for mechanism tests before registering a corrective package.

Run `uv run pytest -q tests/test_res1088.py`.

## Verify

Have someone who did not write the design try to explain a favourable result without the hypothesis. Each such explanation needs a control or a stated limit.

## If it fails

If supply, budget or judges cannot support the comparison, say so and stop. A smaller question is better than a larger one that cannot be answered. After a result exists, the charter is closed: a new idea needs a new charter.

## Example

"Does a higher rank help?" changes one recipe value, so it is an ablation on taught problems. It is not a reason to repeat the whole comparison.
