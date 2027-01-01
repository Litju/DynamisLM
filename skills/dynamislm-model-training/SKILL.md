---
name: dynamislm-model-training
description: Prepare, run and audit adapter training with exact update accounting. Use when writing or changing a trainer, choosing a training recipe, resuming a run, or judging whether a checkpoint is usable.
---

# Model training

## Authority

- `projects/science/student_worker.py` for the training mechanics
- The charter for the recipe, and RES-416 for the bytes

This skill authorizes nothing. Training needs an owner-authorized charter and a live grant.

## Rules

- Rank, accumulation, learning rate and epochs are choices to test. None is an established cause of past failures.
- Every planned update is applied once. An overflow is retried on the same rows at a lower loss scale. A skipped update invalidates the run.
- Loss covers the reply and its end token only. Nothing is truncated.
- Adapter weights stay in float32. The foundation's digest must not change.
- Train in the precision that will be served, and compare the served scores with the trainer's before you trust an arm.
- Loss is a diagnostic. It fell in every degraded Reason run.
- `projects/reason/conversation/worker.py` stays byte-identical, because sealed runs replay through it.

## Procedure

For RES-1109 use `recipe_worker` with the V2.6 FP16 path and verified `campaign_worker.segment` quarters. Compare its gradients and restart with the pinned TRL reference in `tests/test_res1109.py`. See [the workflow](../../docs/research/PROGRAM.md#recipe-discovery-res-1109-current-m2-and-m3).

1. Encode every row with `student_worker.encode` and the pinned tokenizer. Compare reply lengths with the foundation's own replies. Much shorter targets teach shorter answers.
2. Check that every assistant turn, rendered as the server will render it, is the exact token prefix the corpus supervised.
3. Qualify the mechanics on a CPU with a tiny random model: loss against the library, resume against an uninterrupted run, replies against batch size.
4. Freeze the recipe in the charter.
5. Train with `fit`. Save after updates and keep the receipts.
6. To resume, verify the complete checkpoint first: adapter, optimizer state, step counts, loss scale, receipts, schedule and corpus digest. An exported adapter alone cannot resume. Restore it and pass the receipts. The digest of the restored adapter must match the last receipt.
7. Screen the checkpoint with `checkpoint_screen.verdict` before any larger evaluation. The screen can veto and cannot approve.

## Prospective checks

Require replay of the prospective compiler audit and native target masks before fitting. A malformed or denied tool call in the history receives no positive target. Screen checkpoints on completion, discrimination, repetition, retention and severe assertions. Retire a consumed exact-byte grant before starting a new comparison. Score the taught lessons, exact and reworded, before training and at each checkpoint. Join the receipts to the rows first, because a lesson scheduled later has not been taught. Without that gain, a flat comparison cannot tell a weak corpus from a recipe that learned nothing.

Run `uv run pytest -q tests/test_res1088.py`.

## Verify

```bash
uv run pytest -q tests/test_res1048_student.py
```

Three of these tests need torch and peft, and skip without them. Run them in the worker environment before a real run, and report the skip if you cannot.

## If it fails

`TrainingError` names the invariant. Do not raise a tolerance. A non-finite loss, an unchanged adapter or a changed foundation ends the run, and its adapter is not used.

## Example

Loss falls from 2.0 to 0.6 and replies shrink to a tenth of their length. The screen vetoes the checkpoint on length and lost pairs, and the study records `VETOED`.
