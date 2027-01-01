---
name: dynamislm-supervision
description: Build, verify and admit training supervision from registered operations or licensed sources. Use when creating or reviewing SFT rows, fact records, teacher prompts, corpus splits or training grants.
---

# Supervision

## Authority

- [TRAINING_ADMISSION.md](../../docs/operations/TRAINING_ADMISSION.md) for the RES-416 grant and RES-417 screening
- `projects/science/fact_records.py` for the record contract

## Rules

- Truth comes before prose. A row starts from a registered computation or an exact quotation, never from a model's idea.
- Text written by a model has no authority, including its questions.
- Shared words are not support. Check quotation, number, unit, direction and claim level.
- A question about one study shows that study's evidence. A closed-book question contains every premise it needs.
- Use only the views that suit a record. Do not fill a quota.
- Keep complete native answers. Do not force a word count or ban structure.
- Write a tool call as the pinned chat template writes it, with the name first. Sorted keys taught the model to drop the name.
- Put whole twins in every update, so that no stretch of training favours one answer. `projects/football/balance.py` does both.
- Repository codes never appear in a lesson.

## Procedure

For recipe discovery build the private derivative with `projects/football/recipe_corpus.py`. Check parent identities, masked repairs, actual token shares and a new blind sample before requesting one exact grant. See [the workflow](../../docs/research/PROGRAM.md#recipe-discovery-res-1109-current-m2-and-m3).

1. Extract sources with `b2_raw.passages_v2`, using their licence and split role.
2. Build records with `fact_record_from_jats_passage`, `engine_catalog` or a new registered builder.
3. Run `validate_fact_record` with the split manifest, the exclusion screen and the stored XML in `sources`. Engine records are executed again and source records are extracted again. Both must match.
4. Build questions with `build_instruction_specs` and answers with `render_native_instruction`. A model may word the answer through `verbalizer`.
5. Admit rows only through `teacher_rows.admit_verified_supervision`, and export them with `training_export`, which keeps each row's lineage.
6. Report real supply: records, lineages and answer lengths per domain. Another seed adds numbers, not concepts.
7. Have a human scientist audit a random sample, blind to the source of each row, before asking for a grant.
8. Request the RES-416 grant for the exact bytes. Installing it changes the registry and its commitment, and needs no test edit.

## Prospective checks

Run the CPU shortcut audit on rendered conversations before export. Recompute labels through the registered dispatcher. Cross names, aliases, visit positions, distractors, order and wording within family. Reject missing cells, joint shortcuts, duplicates and split ancestry leakage. Compare a held-family nuisance classifier with majority and report uncertainty, number-masked concentration and structural breadth. Verify each receipt, mask failed actions and supervise only authorized corrections and synthesis.

Run `uv run pytest -q tests/test_res1088.py`.

## Verify

```bash
uv run pytest -q tests/test_res1048_phase_a.py tests/test_res1048_phase_b.py tests/test_res416_admission.py
```

## If it fails

Reject the row and keep the reason. If many rows fail for one reason, repair the builder and rebuild. Never edit a row by hand or loosen a check to reach a count.

The checks find wrong numbers, units, quotations and a short list of explicit wordings. They do not understand a paragraph. That is why the human audit is required.

## Example

An answer copies eight words of the source and says that flight time "never overestimates" height. The old word-overlap check passed it. The direction check rejects it.
