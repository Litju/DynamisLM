---
name: dynamislm-refusal-claims
description: Match a claim to its evidence and refuse only the part that is unsupported. Use when writing or grading answers, supervision targets, reports or practitioner output that states change, cause, prediction or meaning.
---

# Refusals and claims

## Authority

[REASONING_CLAIMS_EVALUATION_V1.md](../../docs/architecture/REASONING_CLAIMS_EVALUATION_V1.md) and `dynamislm.refusal`.

## Rules

- Refuse the claim, not the observation. Say what is blocked, why, what is missing, and what can still be described.
- Climb one step at a time: observed value, numerical change, comparable change, change beyond measurement error, practical meaning.
- A before-and-after difference without a comparison condition supports no cause.
- A pattern between athletes says nothing about change within one athlete.
- Refusing a well-posed question is also an error, and it is measured.

## Procedure

1. Write the requested claim in one sentence and find the first premise that fails.
2. Use the registered refusal class and reason code where one exists.
3. Give the strongest statement that the evidence does support.
4. In supervision, a refusal must not also compute the refused result. `fact_records.verify_rendered_supervision` checks this.
5. Pair each refusal with an answerable twin, so that refusing everything scores badly.

## Verify

```bash
uv run pytest -q tests/test_res70_claim_authority.py tests/test_res1048_phase_b.py
```

## If it fails

If a refusal removes valid observations, restore them. If an answer needs a premise that nobody stated, ask for the premise.

## Example

"Did the training block raise jump height?" with one player and two tests: report the 0.035 m difference, refuse the effect, and name the missing comparison condition.
