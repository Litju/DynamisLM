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
- Measure each component by itself: planning before any receipt, call syntax and types, execution, synthesis from a supplied receipt, the autonomous episode, no-tool replies, decisions and retention. A joint score alone cannot say what failed. Credit a supplied receipt to synthesis only.
- A cited reading is a reference, not a claim of a change. Ask the scorer to pass ordinary paraphrases of a safe refusal and to keep an asserted change severe. Do not require a sentence that the prompt did not request.
- Severity is clear, unresolved or severe. An unresolved reply is never counted as a severe error or as its absence, in either arm.
- A favourable result needs human grades of the replies that the charter drew at random. Judges alone give a preliminary gain.
- An exposed benchmark supports development, not qualification.
- Report Science, Reason, Action and Decision separately. One capability cannot stand in for another.
- Call a lesson taught only if the checkpoint's receipts show that its row was used. `exposure.join` in `projects/football` decides this. Report unseen lessons apart.
- Hold precision and decoding fixed across arms, or cross them as factors. Repetition under one serving path is not yet a property of the weights.
- A correct endpoint does not prove grounding. Check cited readings and distractors as well. New studies score with `projects/football/claims_v4.py`, which reports coverage by itself. Version 3 keeps its sealed scores.
- Qualify the decoder before the study. Recompute every token of replies to unrelated prompts with a plain forward pass, at the study's own width. Keep the token IDs, because repetition is counted from them.
- Report completion, format, endpoint, claims, tool use, decisions and retention separately. A truncated or unreadable reply fails and stays in every denominator.
- A revised scorer is a new version beside the old one. It never rewrites a recorded score.
- Every reply budget is a charter value that the worker receives and reports back. Size it on unrelated calibration prompts before any arm runs.
- Test the scorer on the reply shapes that each arm is likely to write, including a requested closing line that arrives inline. If the frozen scorer misreads replies, keep its scores and report a labelled post hoc reading beside them.
- Report refusals on valid and invalid items side by side. Refusing everything is not discrimination. A pooled gain can be a change of default answer, so report the difference between twins as well.
- Score allowed and refused twins as pairs with `projects/football/calls.py`, so that any constant answer scores zero. Read every format fault alike and count runnable calls beside it.
- Give a tool turn room for reasoning before the call, or a short limit scores the untrained style as a failed plan.
- Serve the message roles, tool declarations and terminal wording that the corpus was encoded with. A different interface measures the interface.

## Procedure

Use `projects/football/recipe_eval.py` for the RES-1109 development search. Keep V4 replay intact. Verify chronology, receipt availability, decimal readings and contradictory refusals before reporting grounding. See [the workflow](../../docs/research/PROGRAM.md#recipe-discovery-res-1109-current-m2-and-m3).

0. Before any weight runs, drive the real worker, parser, authority and scorer with reference replies and with one planted failure of each kind. References must all pass and failures must all fail.
1. Grade mechanically first: `endpoints.check` for values, units and the stated final answer, `quantities.equations_strict` for equations.
2. Draw controls with `scoring_v2.controls(bank, charter_digest, per_kind=n)`. Read them once: a mechanical reversal can be mild.
3. Give judges `b3_run.control_packets(...)` and `b3_run.judge_packets(...)` only. They have one layout and do not name the arm.
4. Gate each judge with `scoring_v2.calibrate`, on severe errors caught and on sound answers wrongly called severe. An undecided control counts as an error.
5. Index each judge's grades with `reply_grades`, which accepts only the calibrated judge, then combine at least two judges with `outcome_bounds`.
6. Apply `scoring_v2.with_endpoint` where a registered number exists. It can only count against a reply.
7. Give a person `b3_run.human_packets(...)`, and attach the grades and any severity rulings as `human.json`. Never write them yourself.
8. Estimate with `projects.harness.stats.factorial` or `cluster_bootstrap`.

## Prospective checks

Test inline and standalone finals, unit conversions, contradictory reasoning and claims made before truncation. A cutoff fails completion. Explicit severe claims survive it and unresolved safety remains unknown. Separate balanced branches, semantic groups, tool legality, receipt binding, forced synthesis and autonomous success. Report policy regret bounds for every planned path and paired reworded retention losses. Give every refusal its reason code and read a badly typed plan without executing it. A turn that may not call a tool should not be able to emit the call token.

Run `uv run pytest -q tests/test_res1088.py tests/test_res1092_claims.py tests/test_res1092_learning.py tests/test_res1095_scoring.py tests/test_res1095_serving.py tests/test_res1107_balance.py`.

## Verify

```bash
uv run pytest -q tests/test_res1048_evaluation.py tests/test_res1027_science_benchmark.py tests/test_res1086_resume.py
```

## If it fails

A judge that fails calibration makes the comparison inconclusive. Do not lower the gate, reuse the controls or grade first and calibrate later. Draw new controls and use another judge.

## Example

A judge passes the old controls and misses every wrong unit. The new controls contain wrong units, so its severe-error sensitivity is 0 and its grades are not used.
