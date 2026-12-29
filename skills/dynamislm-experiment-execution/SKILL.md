---
name: dynamislm-experiment-execution
description: Run, resume, account for and tear down an authorized experiment on a CPU or Colab. Use when dispatching stages, handling an interrupted or failed run, checking compute, or replaying a result.
---

# Experiment execution

## Authority

- `projects/harness` for the ledger, runner and runtimes
- The charter's `authorization.gpu`, which records the owner's words with the units, seconds and allocations they cover. A budget that is left over from another study is not authorization.

## Rules

- Rehearse the whole study on a CPU before any allocation.
- An attempt is recorded before it starts. Failed, invalid and interrupted attempts stay in the ledger with their partial output.
- Exit code 0 proves nothing by itself. A stage is complete when its outputs exist and the worker's receipt names the payload it ran.
- A model that reaches its limit or answers badly is a result. A missing slot, another prompt or another configuration is an engineering failure. `projects.harness.slots` names both, and a gate returns `Verdict` so that the ledger records which one closed it.
- A decided charter never runs again. Continuing from its checkpoint needs a new charter that pins the old bytes, and its cost is added to the old cost.
- Run the calibration and baseline preflight before the expensive stage. It must exercise the same controller, payload and worker.
- An allocation with an unknown end is charged for its whole hold.
- No purchase, no second concurrent GPU, and no GPU held during a long review.
- Evidence lives outside every worktree.

## Procedure

1. Clear every blocker that `check` reports.
2. Freeze: `Run.create(directory, charter_bytes, digest)`.
3. Rehearse with `LocalRuntime`, then dispatch with `ColabRuntime` if the charter authorizes a GPU. Both use `run.execute(...)`.
4. Mark a stage `gated` when its result decides whether to continue. The verdict is recorded once, and a closed gate ends the study. To end training and still evaluate, open the gate with `Verdict(..., skip=(...))`. It may name only later stages that the charter gives an `optional` group. A failed optional stage, or one whose evidence is unusable, releases the rest of its group and is not retried. An interrupted one stops the run while required stages remain, because its worker may still hold the GPU. A failed required stage with no attempt left concludes as `INCONCLUSIVE`.
5. Attach reviews with `run.attach`, conclude once with `run.conclude`, then replay.
6. Confirm that no session is left: `status` must show an empty `possibly_running`.

## Verify

```bash
uv run python -m projects.harness status RUN_DIRECTORY
uv run pytest -q tests/test_res1048_harness.py tests/test_res1092_harness.py
```

## Recovery

| Situation | What to do |
| --- | --- |
| The controller died | Call `execute` again. It closes the open attempt as `INTERRUPTED` and keeps its files. |
| Teardown is unverified | Check the provider at once. The watchdog stays armed. Then record the proof with `confirm_released`. |
| Bootstrap failed but the CLI returned 0 | The stage is `INVALID` or the start raises. Read `worker.log`, repair, and use the next attempt. |
| Attempts or budget are used up | Stop. A larger envelope needs a new charter and a new authorization. |
| A gate raised | Nothing was recorded, so the study cannot continue or conclude cleanly. Write gates that return a `Verdict` for unusable evidence. |
| Bound code changed | Before results: review the change and issue a new charter. After results: conclude and replay from the commit the charter binds. |

## If it fails

Never delete or edit a ledger, reuse a directory for another charter, or rerun until a result looks better.

## Example

Colab reports success after two seconds. The receipt is missing, so the stage is `INVALID`, the time is charged, and nothing enters the analysis.
