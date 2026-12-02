# RES-834 A3 training preparation

This specification starts at merged main `4e6eb74e2a47e1fce867bfba9725768c37704212`. It freezes the experimental design before any M2 updates on the 3B foundation model. The calibration proposal requires a separate owner decision. [Specification](../../experiments/a3/spec-v1.json) · [Linear roadmap](https://linear.app/alignerr-cmj/issue/RES-834/a3-comparative-supervised-action-training-m0-vs-step-510-vs-new-lora)

## Corpus and controls

The fresh owner-only Drive readback and E: archive matched byte for byte at SHA-256 `bb72466e4fca4f4b62b94bbb8cbaa349b298b8adb7d3f54a2da1385f49dc0b67`. The eleven archive members matched the E: directory and the merged manifest, including all nine JSONL files and the exclusion ledger. Verified counts are 5,799 TRAIN, 581 DEV and 291 DEV-OOD. The inputs, targets and scientific dispositions are read directly from the V4 bytes. [Custody and exposure evidence](../../experiments/a3/exposures-v1.json)

- **M0** uses untouched SmolLM3-3B at revision `a07cc9a04f16550a088caea529712d1d335b0ac1` with zero and three demonstrations. The three demonstrations are frozen TRAIN examples for grounded absolute change, unavailable relative change and complete abstention. They precede the deployed user turn in the S-hist chat. The context bound is 4,096 tokens for the three-shot arm and 1,536 for the others.
- **M1** uses the frozen step-510 adapter and the S-hist deployed request. The locally available base shards and step-510 bundle passed the existing artifact digest checks.
- **M2** uses fresh LoRAs attached independently to the untouched base. Both use rank 16, alpha 32, dropout 0.05 and q/k/v/o projections. AdamW uses learning rate 0.0002, 3% warmup with linear decay, two epochs, a 16,384-input-token batch limit and seed 541. The existing engine uses one sequence at a time inside the batch and weights gradients by target tokens. Training precision is FP16 base with FP32 adapters. Inference uses the existing stock FP32 greedy path. All arms report C1 and N.
- **Conventional controls** use the exact A2 full-input retrieval implementation and a fixed per-field multinomial Naive Bayes classifier. The classifier uses binary features from the same A2 structural representation, Laplace smoothing of one and ties resolved by the canonical label string. It learns analysis class, operation, support set and both claim axes separately. The frozen observations restrict the allowed IDs.
- A1 did not justify M3 continuation or trigger M4. M2 is the training intervention for this proposal. The general-capability diagnostic uses the first 32 physical rows of the pinned public ARC-Challenge validation Parquet, with zero-shot length-normalized likelihood over the supplied options. It is post-selection evidence. [A1 closeout](A1-REPORT.md) · [Pinned public source](https://huggingface.co/datasets/allenai/ai2_arc/blob/b4aa6eae7e30ce80562db961fd6947ff2d17d590/ARC-Challenge/ai2_arc-validation.parquet)

## Frozen exposure and selection

The primary schema comparison matches example exposure and seeded example order in two epochs. Unequal prompt and assistant lengths change packing, update count and target-token exposure. Bootstrap estimates and comparisons are descriptive of this intervention, including its budget differences. Attribution to the data alone would require an additional budget-matched comparison.

| Schema | TRAIN fraction | Unique examples | Example exposures | Optimizer updates | Input positions | Target tokens incl. EOS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S-hist | 25% | 1,450 | 2,900 | 262 | 4,060,476 | 205,436 |
| S-hist | 50% | 2,900 | 5,800 | 524 | 8,119,368 | 409,786 |
| S-hist | 100% | 5,799 | 11,598 | 1,046 | 16,216,038 | 819,394 |
| S-min | 25% | 1,450 | 2,900 | 196 | 3,091,698 | 147,258 |
| S-min | 50% | 2,900 | 5,800 | 390 | 6,182,484 | 294,102 |
| S-min | 100% | 5,799 | 11,598 | 780 | 12,342,612 | 587,740 |

Input positions exclude the final EOS because it is a prediction target and never fed as context. Cluster-ranked TRAIN subsets are nested. Each learning-curve schedule starts a fresh adapter and retains whole clusters through the boundary. The 25% and 50% endpoints compare data quantity with their disclosed optimization differences. The principal full-data schedules supply the candidates for progression. All later training schedules, including the learning-curve runs, require measured-envelope approval.

The common optimizer comparison uses cursor 780 on both full-data schedules. S-hist has seen 8,660 examples and 611,155 target tokens there, compared with 11,598 and 587,740 for S-min. The near-matched target comparison uses S-hist cursor 749 and S-min cursor 780. The target difference is 522 tokens at complete batches. These are separate budget contrasts. Wall time, schedule span, examples, input positions and target tokens are reported for each. Neither cursor implies equal hardware compute.

Full-data DEV candidates are S-hist cursors 262, 523, 749, 780 and 1,046, and S-min cursors 195, 390 and 780. Select the highest cluster-weighted C1 acceptable intent on DEV, then earlier cursor, then S-hist for exact ties. The one frozen gold action per V4 request defines acceptable intent as complete EOS and exact normalized class, operation, support and both claim axes. A malformed or incoherent output earns zero. The chosen checkpoint is fixed before DEV-OOD scoring. DEV-OOD and the historical A1 cohort have no selection or tuning role.

The progression check uses 10,000 paired scenario-cluster bootstrap draws, seed 834, equal weights for clusters and equal row weights within each cluster. Each draw subtracts the strongest of the four fixed M0 shot × decoder arms on the same resampled clusters. Report exact intent, per-field and joint-claims accuracy, contrasts, completion and parser validity separately from actual deterministic admission and numerical fidelity. Numerical correctness requires a bound source, actual admitted execution and a signed value and unit oracle. Dataset sidecar outcomes describe the gold action only. The advancement gate is intent ≥ 70% with 95% lower bound ≥ 55% and gain ≥ 20 pp with paired lower bound strictly above zero. Conventional methods and DEV-to-DEV-OOD gaps are reported separately.

## CPU qualification and reproducible commands

The whole TRAIN set was rendered and tokenized for both schemas against the pinned tokenizer, checked against the V4 counts and targets, and packed by the historical batching function. A tiny, fresh random SmolLM3 on the CPU-only Torch build used three verified TRAIN requests per schema to check the actual C1 token paths, target-only causal shift, EOS, and exact one-update pause and two-update continuation. The adapter fingerprints, cumulative loss, optimizer, scheduler, scaler and RNG state matched uninterrupted runs. This is a mechanical test of the training path. [CPU receipt](../../experiments/a3/cpu-training-qualification-v1.json)

The DEV-only retrieval and classifier controls scored 90.34% and 83.63% cluster-weighted exact intent on 581 rows in 507 clusters. All 581 frozen DEV three-shot prompts rendered within 1,948–2,321 tokens. These checks are conventional diagnostics and prompt validation. [Baseline evidence](../../experiments/a3/dev-cpu-baselines-v1.json) · [Model artifact verification](../../experiments/a3/model-artifact-verification-v1.json)

```bash
uv sync --frozen --group tokenizer-check
uv run --no-sync python -m scripts.res834_a3_plan preflight "$A3_DATASET" "$A3_E_ARCHIVE" "$A3_DRIVE_READBACK"
PYTHONPATH="$PWD:$PWD/src" "$A3_CPU_PYTHON" -m scripts.res834_a3_cpu "$A3_DATASET" "$A3_CPU_SCRATCH"
```

The CPU qualification interpreter uses PyTorch 2.14.1+cpu, Transformers 4.53.0, PEFT 0.16.0 and Tokenizers 0.21.1. The smoke uses new temporary directories and writes diagnostic checkpoints outside Git. The verified tokenizer stays at `/mnt/e/DynamisLM-A0/a01/tokenizer`.

## Separate Colab calibration authorization

The proposed workload uses two consecutive **Tesla T4 Colab allocations**, up to **45 minutes each**, **90 minutes total**, **4 CU aggregate**, and expires **48 hours after owner approval** at the latest. The live provider estimate and available balance govern whether an allocation can start. Reserve the expected cost of its whole allowed window against the remaining aggregate cap. Track elapsed time from allocation, including setup and teardown. If the profile, ledger or balance cannot be verified, leave the allocation unstarted. [Colab resource policy](https://research.google.com/colaboratory/faq.html) · [Exact proposal](../../experiments/a3/calibration-proposal-v1.json)

- **Reference allocation** runs exactly four updates from a fresh adapter for each schema using the first updates of its full frozen schedule. The training engine publishes and verifies cursor 2 immediately after serialization, before starting update 3. Training then continues with the same live model, optimizer and RNG. The worker also persists cursor 4.
- **Resume allocation** starts on a fresh Colab VM. It restores cursor 2 for each schema and runs two updates per schema to cursor 4. It verifies the resumed final archive on Drive before comparing final adapter, optimizer, scheduler, scaler, RNG, loss and target-token state with the uninterrupted reference. Across both allocations the cap is twelve updates.
- Stop on mismatched runtime or model identity, wrong accelerator, insufficient memory, nonfinite loss or overflow, checkpoint mismatch, or either resource cap. The operator monitors the CU balance and disconnects at completion or cap. The worker bounds update cursors and the allocation-time window. It cannot read or cap Colab billing. Diagnostics stay in the owner-private Drive directory. The calibration checkpoints are ineligible for checkpoint selection.

Each completed schema has an exclusive, readback-verified receipt. On a parity failure the worker retains both final archives and writes the observed digests, state differences and failure classification into the partial phase receipt. An interruption or exception blocks a completed phase receipt. The durable progress log includes completed optimizer updates, serialization and cursor-2 publication. Run each newly approved calibration in its own private directory.

After the owner authorizes the exact proposal SHA-256 and reviewed commit in Linear, confirm the authenticated comment author before provisioning. Materialize the grant locally on the owner-controlled Colab runtime. The worker checks this binding and time window. The grant file is operator-supplied evidence and has no independent authentication. Required fields are `schema=RES834_OWNER_CALIBRATION_GRANT_V1`, `decision=APPROVE_CALIBRATION_ONLY`, `proposal_sha256`, `head`, `owner_approval` (the authenticated RES-834 Linear comment URL), `issued_at` and `expires_at` in UTC, and `drive_directory` as the approved absolute private mount path. The proposal file deliberately supplies no executable grant.

The original grant bound commit `b3330c7ce32a18dccafac2e1a484056bb23c7551`. It remained unused. The repair keeps the proposal bytes and requests fresh owner approval of the exact repaired commit recorded on draft PR #80. Passing exact-head hosted CI and independent review are required before dispatch. [Original authorization](https://linear.app/alignerr-cmj/issue/RES-834/a3-comparative-supervised-action-training-m0-vs-step-510-vs-new-lora#comment-a617fe33-d4cc-4bf4-bf26-d03bdbfa21ee) · [Draft PR #80](https://github.com/Litju/DynamisLM/pull/80)

Prepare a TRAIN-only copy on CPU first. From the verified corpus, copy `manifest.json`, `train.audit.jsonl`, `train.s-hist.jsonl` and `train.s-min.jsonl` to the owner-controlled input directory. The worker rechecks both schemas' exact token digests and batch exposure. Stage the pinned public snapshot using the file inventory in `scripts/a03_model_core.py` and the tokenizer manifest. Reuse the Colab dependency installation and CUDA 13.0 torch build from `scripts/a1_colab_worker.py`, including `experiments/a0/requirements-colab.txt` and `experiments/a02/training-requirements-v1.txt`. In the approved checkout, with `PYTHONPATH` including the repository and its `src` directory, these are the calibration training invocations. `A3_DATASET` in Colab points to the TRAIN-only copy. Set `A3_REMAINING_SECONDS` from the allocation's time and CU ledger immediately before each invocation, reserving teardown time. The outer timeout bounds blocking library calls.

```bash
# First authorized allocation, after the owner records its UTC start.
timeout -k 5s "${A3_REMAINING_SECONDS}s" "$A3_COLAB_PYTHON" -m scripts.res834_a3_calibrate reference \
  --snapshot "$A3_SNAPSHOT" --dataset "$A3_DATASET" --drive "$A3_PRIVATE_DRIVE" \
  --scratch /content/res834-reference --approval "$A3_GRANT" --allocated-at "$A3_ALLOCATION_UTC"

# Second authorized allocation on a fresh VM with its own recorded UTC start.
timeout -k 5s "${A3_REMAINING_SECONDS}s" "$A3_COLAB_PYTHON" -m scripts.res834_a3_calibrate resume \
  --snapshot "$A3_SNAPSHOT" --dataset "$A3_DATASET" --drive "$A3_PRIVATE_DRIVE" \
  --scratch /content/res834-resume --approval "$A3_GRANT" --allocated-at "$A3_ALLOCATION_UTC"
```

Download both verified phase receipts after teardown. Use the clean checkout of the approved commit and provide its original local grant with `--approval`. Record an operator lifecycle receipt with the same `binding` as the worker receipts, the measured aggregate `observed_compute_units`, and entries for `reference` and `resume`. Each entry contains UTC `allocated_at`, `teardown_started_at` and `verified_absent_at` timestamps, plus `target_absent: true` after provider verification. Keep the underlying provider observations with the private calibration diagnostics. The timestamps separate allocation and provisioning, worker execution, handoff and teardown.

The estimator projects each of the six TRAIN schedules. Supply a JSON object with keys `s-hist:25`, `s-hist:50`, `s-hist:100`, `s-min:25`, `s-min:50` and `s-min:100`. Each value is the intended list of nonfinal session-end optimizer cursors in increasing order. An empty list models a single session. The final cursor is implied by the frozen schedule.

The projection measures runtime initialization, model loading, adapter attachment, dataset verification and tokenization, checkpoint restoration, optimizer updates, serialization and Drive publication/readback separately. It uses the larger of the observed slowest update extrapolation and the slowest input-token-normalized extrapolation. The cost schedule includes the cursor-0 serialization, local saves every ten updates, frozen evaluation checkpoints, terminal checkpoints and the training engine's final save at each session boundary. Supply the frozen evaluation cursors to the engine's optional `checkpoint_cursors` argument for approved full training. Coincident periodic and evaluation writes share one save. The engine's stop save still applies. Drive transfers are counted once at each evaluation or session-end cursor, and each resumed session restores its prior boundary checkpoint. Recurring training-engine work is charged once per session. The calibration progress journal is excluded from projections. The estimator checks the proposal and plan digests and verifies that the recorded events fit within each worker window. CU projections use the higher of the provider rate and the ledger spend divided by total verified allocation time. The 1.25 multiplier applies to each training estimate. These are extrapolations from four initial T4 updates per schema and the cursor-2 resume, with observed rate and explicitly planned boundaries.

```bash
uv run --no-sync python -m scripts.res834_a3_plan envelope reference.json resume.json \
  --observed-cu-per-hour "$A3_MEASURED_RATE" --lifecycle lifecycle.json \
  --session-boundaries session-boundaries.json --approval "$A3_GRANT"
```

The evaluation ledger separates baseline DEV generation, full-data DEV checkpoint selection, subset DEV learning-curve evaluation and terminal DEV-OOD and ARC evaluation. It counts C1 and N as separate generations and DEV validation loss as a separate example pass. Reuse the full-data endpoints already costed for checkpoint selection in the learning curves. The two existing conventional controls run on CPU. Evaluation timing lies outside this calibration. If representative timing evidence is separately available under the same rate, pass `--evaluation-timings` with each measured workload's `seconds_per_unit` and `fixed_seconds` for startup and teardown. Unknown evaluation costs are reported as unmeasured and excluded from training totals.

### A100 fallback after a T4 allocation refusal

The [A100 fallback proposal](../../experiments/a3/calibration-proposal-a100-v1.json) retains the frozen data, revision, workload, private Drive destination, and aggregate 4 CU cap. A fresh approval must bind the A100 proposal hash and the exact reviewed commit. The original T4 proposal remains available by its own grant hash. Full M2 training and evaluation require separate approval.

Use the CLI to request one A100 with allocation retries disabled. Check the authenticated inventory, balance, startup debit and live A100 rate immediately after assignment, before mounting Drive or running model setup. For phase 1 reserve half the remaining budget after deducting observed spending and the proposal's 0.20 CU aggregate billing reserve. For phase 2 use the whole remaining budget after those deductions. Use the more conservative of the observed balance debit and elapsed-rate accounting when computing spending. Set the hard allocation deadline to the shorter of 45 minutes and the whole seconds that this budget covers at the live rate. Reserve 180 seconds of that window for verified teardown. Stop if the provider state cannot be verified, the rate changes, or the remaining window cannot cover work and teardown.

The A100 worker infers its hardware profile from the grant. Use the pinned environment installer with `install_environment("A100")`. Add `--observed-cu-per-hour "$A3_MEASURED_RATE" --spent-cu "$A3_SPENT_CU"` to both worker invocations. Bound each invocation and the independent watchdog by the rate-derived allocation deadline. Use a fresh runtime of the same A100 model, compute capability and VRAM size for resume. The estimator accepts A100 receipts only with the same bound proposal, runtime profile and rate-derived limits. A100 measurements remain separate from T4 measurements.
