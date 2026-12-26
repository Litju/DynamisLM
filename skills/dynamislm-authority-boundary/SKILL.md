---
name: dynamislm-authority-boundary
description: Keep numerical science in registered deterministic operations and out of the language model. Use when a model proposes or explains calculations, when adding a tool or operation, or when supervision or grading needs a trusted number.
---

# Authority boundary

## Authority

- [Constitution V2](../../docs/architecture/SCIENTIFIC_CONSTITUTION_V2.md)
- The registered inventory: `dynamislm.qualification.build_registered_operation_inventory()`

## Rules

- A model may interpret a question, choose an analysis, request an operation, explain its result and refuse.
- Registered Python owns formulas, arithmetic, units, events, statistics, uncertainty, thresholds and comparability verdicts.
- A model's number, formula or verdict is never an input to authority. This includes numbers in a question that a model wrote.
- An operation that is deferred, rejected or represent-only is a refusal, not a gap to fill.

## Procedure

1. Look up the operation and its disposition:

   ```bash
   uv run python -c "from dynamislm.qualification import build_registered_operation_inventory as i; [print(e.disposition, e.operation_id) for e in i()]"
   ```

2. If it is `IMPLEMENTED`, call it and keep its identifier and version with the result.
3. If it is not, refuse with the registered reason. A new operation needs a decision record first.
4. To check numbers in text, use `projects.science.quantities.verify_numerical_provenance` with `question_trusted=False`. It checks sign, unit, dimension and source.

## Verify

```bash
uv run python scripts/res71_reference_cases.py --digest
uv run pytest -q tests/test_res71_qualification.py tests/test_res1048_phase_a.py
```

## If it fails

`UNVERIFIABLE` means that no source supports a number. Do not relabel it as background knowledge. Add the source, compute it with a registered operation, or remove it.

## Example

A teacher writes "a 0.17 s contact time" in its own question and uses it in the answer. The arithmetic is right and the number is still unsupported, so the row is rejected.
