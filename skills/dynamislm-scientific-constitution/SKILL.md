---
name: dynamislm-scientific-constitution
description: Check project scope and scientific authority before changing architecture, population, claim boundaries or what the model may compute. Use when a change touches docs/architecture, the target population, scientific domains, or the line between model and deterministic Python.
---

# Scientific constitution

## Authority

- Current: [SCIENTIFIC_CONSTITUTION_V2.md](../../docs/architecture/SCIENTIFIC_CONSTITUTION_V2.md).
- Retained unless superseded: [measurement and provenance](../../docs/architecture/MEASUREMENT_DATA_PROVENANCE_V1.md) and [reasoning, claims and refusal](../../docs/architecture/REASONING_CLAIMS_EVALUATION_V1.md).
- Provenance only: the V1 constitution and the P1 execution contract. Do not cite them for current scope.

## Rules that a change must keep

- The canonical population is senior men's professional first-team football in a top domestic division. Other populations can support measurement methods, never football norms or thresholds.
- The scientific world is performance testing, external load and longitudinal football context. The twelve test families are one part of it.
- Knowing about a quantity, being allowed to compute it and being allowed to claim it are three separate scopes.
- Accepted numbers come from registered deterministic Python.
- `SCIENTIFIC_ENGINE_GATE` is `PASS` ([receipt](../../docs/qualification/RES71-GATE-RECEIPT.json)). That gate allows model work to be proposed. Each GPU run, training grant and release still needs its own authorization.

## Procedure

1. Name the clause the change touches. If none, this skill does not apply.
2. Decide whether it is a new identity, method or rule under the constitution, or a change to the constitution. The first is normal work. The second needs an explicit owner decision.
3. For a new identity or method, continue with `dynamislm-evidence-decision`.
4. Record the scope decision in the PR's authority-impact answers.

## Verify

```bash
uv run python scripts/repository_policy.py
uv run pytest -q tests/test_kernel.py
```

## If it fails

Stop when a request would treat another population as canonical, move numerical authority into a model, or edit V1 history. Report the clause and the smallest owner decision that would resolve it.

## Example

A request to "add U21 norms for sprint speed" conflicts with the canonical population. The U21 study can still support the timing method, recorded as indirect measurement evidence.
