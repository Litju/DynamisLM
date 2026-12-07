# RES-834 evaluation-only recovery

The first T4 request stopped at Drive mounting. The owner-authorized retry completed all 35 S-min training updates on the same T4 that mounted the private Drive folder. The FP32 admission check stopped the worker before the first DEV generation. The failure receipt did not distinguish retained training allocations from a free-VRAM shortfall. The two settled requests total 1,776.331023 seconds and 0.6513213751 CU under conservative accounting. Both endpoints were verified absent. [Training outcome and settlement](https://linear.app/alignerr-cmj/issue/RES-834/a3-comparative-supervised-action-training-m0-vs-step-510-vs-new-lora#comment-5f23e76d-d25a-41d5-88a1-176d76046763)

The terminal cursor consumed 513 TRAIN examples, 545,339 input positions and 26,042 target tokens. Target-weighted mean TRAIN loss was 0.07328943. Per-update loss per target token was 0.56565710 at update 1 and 0.00512453 at update 35. Optimizer work took 1,093.276 seconds. The 35-record loss trajectory was independently reconciled with the terminal checkpoint. The verified archive and receipt live on owner-private Drive and E:. [Frozen archive, receipt and loss identities](../../experiments/a3/pilot-eval-proposal-v1.json)

## Evaluation authorization

The pending decision is `APPROVE_PILOT_EVAL_ONLY` for the exact proposal SHA-256 and reviewed evaluation commit. The original training head and approval remain in the terminal identity. This amendment can authorize one additional T4 request after the two settled pilot requests. It permits 4,500 seconds through verified teardown and 1.8 CU for that request, within the original cumulative 7,200 seconds and 3 CU. Before this request, the cumulative time remaining is 5,423.668977 seconds and 2.3486786249 CU. Preserve the 180-second teardown and 0.12-CU billing reserves and keep automatic retries disabled. The earlier 1.32 CU/h observation is a planning rate. Confirm live rate and exclusive T4 assignment before provisioning. [Evaluation-only proposal](../../experiments/a3/pilot-eval-proposal-v1.json)

Use the existing bounded Colab operator flow and repaired kernel readiness timeout. Read idle inventory and balance, validate the proposal, owner grant and byte-pinned original settlement ledger, then arm the independent watchdog before requesting an assignment. Recalculate funded deadlines from the live rate and debit, use the earlier deadline, and reserve the teardown window. Verify the private Drive mount and exact snapshot before starting a **new Python process** under an outer timeout. The worker receives the historical settled ledger and a separate active evaluation ledger under the new grant. Settle and verify provider absence before treating a complete score receipt as final.

Use `RES834_A3_PILOT_EVAL_GRANT_V1` with the decision, `head`, `proposal_sha256`, `original_ledger_sha256`, `owner_approval` and `issued_at` and `expires_at` in UTC. Verify the cited Linear comment and authenticated owner before staging the private grant. Use `RES834_A3_PILOT_EVAL_LEDGER_V1` with the binding returned by `validate_grant` and the same provider observation fields as the original pilot. The evaluation ledger has an empty `prior` until its sole request settles. Carry the two earlier rows in the original byte-pinned ledger supplied separately to `prelaunch_budget`, `post_assignment_budget`, and `validate_settlement` in `scripts.res834_a3_pilot_eval_budget`. All three functions also take the exact evaluation proposal bytes.

```bash
python -m scripts.res834_a3_pilot_eval \
  --snapshot "$A3_SNAPSHOT" --inputs "$A3_PILOT_INPUTS" \
  --checkpoints "$A3_TRAINING_DRIVE" --drive "$A3_EVAL_DRIVE" \
  --scratch "$A3_EVAL_SCRATCH" --approval "$A3_EVAL_GRANT" \
  --original-ledger "$A3_SETTLED_PILOT_LEDGER" --ledger "$A3_EVAL_LEDGER"
```

## Clean FP32 evaluation

The worker verifies the sealed packet and checkpoint archive, restores the complete cursor-35 adapter and checks the original training identity and exposure. Archive validation extracts the existing checkpoint on disk. The worker has no optimizer or training call. Before any FP32 model load, it durably records CUDA allocated, reserved, free and total bytes plus visible NVIDIA compute processes. Admission requires zero allocated bytes in the fresh process and at least 14 GiB of free VRAM. The receipt independently reports `RESIDUAL_CUDA_ALLOCATIONS` and `INSUFFICIENT_FREE_VRAM` when the respective checks fail. NVIDIA diagnostic failures have an explicit availability status. [NVIDIA process-query documentation](https://docs.nvidia.com/deploy/nvidia-smi/index.html#selective-query-options)

The existing FP32 greedy C1 evaluator runs the unchanged M0 zero-shot, M0 three-shot and trained M2 arms over the frozen 49 DEV cases. Matched and full retrieval and paired scoring use the original packet and scorer. The worker keeps evaluation authority separate from historical training identity and binds outputs to the terminal archive. DEV-OOD remains sealed. The frozen pilot and full A3 advancement criteria continue to govern interpretation.
