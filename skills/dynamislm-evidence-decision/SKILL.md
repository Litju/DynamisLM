---
name: dynamislm-evidence-decision
description: Settle one unresolved scientific definition with targeted evidence and a decision record. Use when implementation is blocked by a missing measurement definition, estimator, threshold, uncertainty model or comparability rule.
---

# Evidence decision

## Authority

[docs/decisions](../../docs/decisions/README.md), under the V2 constitution.

## Rules

- Research is pulled by a concrete implementation question. A literature sweep without one is out of scope.
- A decision comes before the code that depends on it.
- Pooled statistics come from deterministic Python, never from a model's reading.
- A decision that changes scientific authority or an acceptance threshold needs independent human review.

## Procedure

1. Search existing decisions first. Many definitions are settled.
2. Write the question so that it has one answer.
3. Read primary sources. Record population, method and whether each source is direct or indirect evidence.
4. Write a record in `docs/decisions`, named like the existing ones: question, sources, applicability, decision, alternatives, assumptions, limits, version, and the code and tests that realize it.
5. Add the file to `.repo-policy/noncode-inventory.tsv`.
6. Register the identity or method, implement it, then test it.

## Verify

```bash
uv run python scripts/repository_policy.py
```

## If it fails

If the evidence does not settle the question, record that and refuse the operation. An open question is a valid outcome.

## Example

Takeoff could be detected at 10 N or 20 N. The decision names the threshold for this method version. The other threshold becomes a different method, not a correction.
