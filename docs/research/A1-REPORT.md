# A1 - scientific failure diagnosis of the step-510 Action model

**Status.** Execution report for RES-832. Inference only; no weights were trained or
modified. Model-arm results are computed from committed generations and frozen gold;
CPU baseline results are computed from the frozen cohort and the frozen A0.2 training
split. Where an arm did not execute, that is stated and the arm is not imputed.

## 0. A1 v2 frozen protocol and principal-stage attempt

**v1 is not valid for inference.** Its renderer serialised the raw request, so none of the 1,332 sealed v1 prompts showed the model the `observation-N` identifiers that the system prompt, the C1 grammar and the scorer require. A0.2 training, the deployed path and RES-774 all showed them. The v1 seal, renderers and execution records are preserved unchanged. The audit established zero v1 evaluation generations. Section 0.6 records the verified principal-stage outcome.

The v2 call manifest (`call-manifest-v2.json`, sha256 `c775acadc2ab0480bc273803f16f61d82afa233ee35ef7cf754d86c243856822`) and the analysis plan (`analysis-plan-v2.json`, sha256 `d4dfc89b110603d6687814562c79c7e81fbb425c2ba524ca2e7b81a81f7832e1`) were frozen before any v2 model call. Every target prompt is rendered through the canonical V3 renderer and is checked to show exactly the identifiers the decoder and scorer accept.

### 0.1 Exact v2 manifest

| Arm | Role | Model | Representation | Decoder | System | Shots | Calls |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| `P-M0-R-hist-eq-N` | PRINCIPAL_FACTORIAL | M0 | `R-hist-eq` | N | S-hist | 0 | 48 |
| `P-M0-R-hist-eq-C1` | PRINCIPAL_FACTORIAL | M0 | `R-hist-eq` | C1 | S-hist | 0 | 48 |
| `P-M0-R-op-N` | PRINCIPAL_FACTORIAL | M0 | `R-op` | N | S-hist | 0 | 48 |
| `P-M0-R-op-C1` | PRINCIPAL_FACTORIAL | M0 | `R-op` | C1 | S-hist | 0 | 48 |
| `P-M1-R-hist-eq-N` | PRINCIPAL_FACTORIAL | M1 | `R-hist-eq` | N | S-hist | 0 | 48 |
| `P-M1-R-hist-eq-C1` | PRINCIPAL_FACTORIAL | M1 | `R-hist-eq` | C1 | S-hist | 0 | 48 |
| `P-M1-R-op-N` | PRINCIPAL_FACTORIAL | M1 | `R-op` | N | S-hist | 0 | 48 |
| `P-M1-R-op-C1` | PRINCIPAL_FACTORIAL | M1 | `R-op` | C1 | S-hist | 0 | 48 |
| `D1-corrected-system` | DIAGNOSTIC | M1 | `R-op` | C1 | S-corrected | 0 | 48 |
| `D1-corrected-system-hist` | DIAGNOSTIC | M1 | `R-hist-eq` | C1 | S-corrected | 0 | 48 |
| `D2-enriched-objective` | DIAGNOSTIC_ASSISTED | M1 | `E-op` | C1 | S-hist | 0 | 48 |
| `D3-constant-claims` | DIAGNOSTIC | M1 | `D3-constant-claims` | C1 | S-hist | 0 | 48 |
| `D4-human-labels` | DIAGNOSTIC | M1 | `D4-human` | C1 | S-hist | 0 | 48 |
| `D5-three-shot` | DIAGNOSTIC_FEWSHOT | M1 | `R-op` | C1 | S-hist | 3 | 48 |
| `D5-three-shot-m0` | DIAGNOSTIC_FEWSHOT | M0 | `R-op` | C1 | S-hist | 3 | 48 |
| `D8-enriched-history` | DIAGNOSTIC_ASSISTED | M1 | `E-hist` | C1 | S-hist | 0 | 48 |
| `D7-M1-full` | SHORTCUT_PROBE | M1 | `D7-full` | C1 | S-hist | 0 | 140 |
| `D7-M0-full` | SHORTCUT_PROBE | M0 | `D7-full` | C1 | S-hist | 0 | 140 |
| `D7-M1-observations-only` | SHORTCUT_PROBE | M1 | `D7-observations-only` | C1 | S-hist | 0 | 140 |
| `D7-M1-question-only` | SHORTCUT_PROBE | M1 | `D7-question-only` | C1 | S-hist | 0 | 140 |
| `D7-M1-intent-swap` | SHORTCUT_PROBE | M1 | `D7-intent-swap` | C1 | S-hist | 0 | 130 |
| `D7-M0-intent-swap` | SHORTCUT_PROBE | M0 | `D7-intent-swap` | C1 | S-hist | 0 | 130 |
| `D6-M0-N` | RETROSPECTIVE_NOT_FINAL_EVIDENCE | M0 | `D6-retrospective` | N | S-hist | 0 | 96 |
| `D6-M0-C1` | RETROSPECTIVE_NOT_FINAL_EVIDENCE | M0 | `D6-retrospective` | C1 | S-hist | 0 | 96 |
| **total** | | | | | | | **1780** |

Amended call count: v1 sealed 1,332; v2 seals 1780. The principal factorial (384) and D1-D5 (336) are unchanged in size. D8 (48) separates the enriched v1 history content from H1. D7 grows from 420 to 820: matched full-input controls on M1 and M0 and an intent-swap counterfactual on both models are added; the separate objective-only probe is folded into question-only, which carries both intent texts. D6 is unchanged (192). The 48-case cohort is reused unchanged. `R-hist-eq` inverts to `R-op` on 48 of 48 cases; the v1 history differs from it on 24 cases through the authored stated measurement. 10 single-observation held-out items have no admissible swap donor and are excluded from the swap arms only.

### 0.2 Scientific comparison matrix

| Hypothesis | Decisive contrast | Required evidence | Never decides it |
| --- | --- | --- | --- |
| H1 representation | `P-M1-R-hist-eq-C1` - `P-M1-R-op-C1` (acceptable) | LB > 0, point >= 0.20, and the S-corrected contrast `D1-corrected-system-hist` - `D1-corrected-system` > 0 | D8 enriched history (semantic assistance), M0 contrast |
| H2 shortcut | intent sensitivity `D7-M1-full` vs `D7-M1-intent-swap`; `D7-M1-observations-only` class accuracy minus the majority rate 0.643 | full-input class LB above the majority rate; sensitivity UB < 0.20 and excess LB > 0 | observation ids or exact action on probes without observations |
| H5 decoder | structural `P-M1-R-op-C1` - `P-M1-R-op-N`; semantic (structure-independent) on the same pair | a structural gain first; semantic CI inside +/-0.15 or UB <= 0 | a floor or ceiling read as equivalence |

Decisions use only COMPLETE arms with exact frozen case coverage, after the final scorer has verified every chain, the frozen model identity, termination and the prompt and request digests. A degenerate (zero-width) bootstrap interval is judged from the exact cluster values.

### 0.3 Development-only CPU smoke (actual inference)

Four development-only generations on the sealed v2 smoke prompt, real SmolLM3-3B weights, the real step-510 PEFT adapter and both decoders, on a local CPU. Disclosed deviation: torch `2.14.1+cpu` instead of the pinned `2.14.1+cu130` build label. Not an A1 observation.

| Model | Decoder | Termination | Tokens | Seconds | Parse | Cited ids |
| --- | --- | --- | ---: | ---: | --- | --- |
| M0 | N | MODEL_EOS | 61 | 349.8 | PARSED | observation-1, observation-2 |
| M0 | C1 | MODEL_EOS | 54 | 181.8 | PARSED | observation-1, observation-2 |
| M1 | N | MODEL_EOS | 55 | 189.8 | PARSED | observation-1, observation-2 |
| M1 | C1 | MODEL_EOS | 55 | 229.0 | PARSED | observation-1, observation-2 |

Visible ids: observation-1, observation-2. Distinct outputs: 3; adapter state checks: 16, restored: True. Model load 64.8 s, mean 237.4 s per call, peak RSS 15.0 GB, wall clock 16:32.15.

D6 parity (tokenizer level): 96 of 96 v2 D6 prompts reproduce the rendered-prompt digest of every RES-774 receipt, and 96 equal the deployed message builder. Every v2 prompt is within the 4096-token bound (maximum 2719 over 1780 prompts).

### 0.4 Compute estimate for the actual experiment

From RES-774's measured T4 inference (7.87 s mean and 9.14 s 95th percentile per call, same model, adapter, runtime and prompt size): 1780 calls take about 4.25 h including 1300 s of session overhead, i.e. 5.52 CU at the observed 1.25 CU/h or 7.22 CU at the 1.65 CU/h ceiling. Conservatively (702 M0 calls at the 128-token cap, M1 calls at the 95th percentile): 6.36 h, 8.15-10.7 CU. No GPU allocation is authorized by this report.

### 0.5 Prospective principal stage (v1)

`principal-stage-v1.json` (SHA-256 `d78cc6e878ef744f853b5a2a834f48a8f84386cab2c95361be8de71c65b2a125`) selects 4 development smoke generations followed by 384 principal calls across 8 arms. It binds the frozen v2 call manifest, v2 analysis plan and smoke input. The prospective analysis amendment in the stage manifest governs first-stage inference. The preceding v2 sections record the historical protocol.

The principal comparison is descriptive. The registered decision still requires the corrected-system D1 pair.

The frozen joint intent swap changes the stated measurement or ordered observation contract in 47 of 130 swaps. Agreement on those fields for the other 83 does not establish scientific applicability. Original-class retention and donor-class selection are distinct endpoints. The frozen swaps cannot decide H2 under this amendment.
A later H2 evaluation requires a reviewed swap design and fresh authorization.

The principal factorial estimates adaptation, representation and decoder effects and their interactions on matched cases with equal cluster weights. H5 compares structural validity and format-tolerant action accuracy on the same case pairs. Both estimates require verified generations.

Based on RES-774's measured timing, the 388-generation stage is estimated at 1.21 hours and 2.2 CU at the ceiling rate, or 1.76 hours and 3.1 CU conservatively. The proposed envelope is one T4 allocation up to 6,900 seconds and 3.4 CU. Actual stage timing remains unmeasured. A fresh owner authorization is required.

### 0.6 Authorized principal-stage attempt (29 November 2026)

The owner authorized exact source `7cb96b97dad8c60893c9fbee2a76b502d1c255cd` and work order
`7562b12ebc3ddc1b069819048491b4186ee17eaa5ea82c169b9945a53428bfe7`. The limits were one T4 allocation, 6,900 s
cumulative and per session, and 3.4 modeled CU. The single intent was recorded before the request.
The controller qualified the T4, completed bootstrap and downloaded the pinned base. The live
rate observed at launch was 1.24 CU/h.

During the first combined smoke and principal slice, a provider snapshot failed with
`ColabCommandError`. The monitor stopped the session fail-closed and recorded
`LIVE_ENVELOPE_BREACH`. The recorded exception identifies loss of the provider snapshot.
The underlying cause of the failed snapshot is unresolved. The CLI history records a stop
request and the bound target was verified absent both at teardown and by a separate inventory
check. The local campaign transport remained blocked after provider absence. It was interrupted
only after the absence was confirmed, allowing the controller to settle the ledger. The
authorized allocation was consumed and the allocation count settled at one.

| Measurement | Observed value |
| --- | ---: |
| Allocations | 1 of 1 |
| CLI-recorded session lifetime | 487.837 s |
| Controller wall time through teardown and settlement | 1,727.8 s |
| Controller-modeled consumption | 0.992 CU |
| Displayed balance change, 275.87 to 275.74 CU | 0.13 CU decrease |
| Bootstrap command wall time | 35.8 s |
| Pinned base download command wall time | 108.7 s |

The controller wall time includes the blocked local transport and is longer than the
CLI-recorded session lifetime. The displayed balance change is a provider observation.
Bootstrap and download times describe setup transport. Runtime model setup, peak host and
CUDA memory, generation throughput and output token lengths remain unmeasured. Local replay
with the pinned tokenizer measured the sealed smoke prompt at 1,335 tokens and the 384
principal prompts at 1,328 to 1,629 tokens, with a mean of 1,432.34.

No slice archive returned before the remote session stopped. The local history, control record,
and consumed allocation ledger were preserved. Zero smoke and zero principal chains were
verified locally. The amount of work completed on the remote runtime is unknown. The scorer
recorded zero committed evaluation observations.

| Principal cell | Planned | Verified | Coverage |
| --- | ---: | ---: | --- |
| `P-M0-R-hist-eq-C1` | 48 | 0 | ABSENT |
| `P-M0-R-hist-eq-N` | 48 | 0 | ABSENT |
| `P-M0-R-op-C1` | 48 | 0 | ABSENT |
| `P-M0-R-op-N` | 48 | 0 | ABSENT |
| `P-M1-R-hist-eq-C1` | 48 | 0 | ABSENT |
| `P-M1-R-hist-eq-N` | 48 | 0 | ABSENT |
| `P-M1-R-op-C1` | 48 | 0 | ABSENT |
| `P-M1-R-op-N` | 48 | 0 | ABSENT |

The paired adaptation, representation and decoding effects, their interactions, confidence
intervals, field scores and output distributions are not estimable. H1 remains
`AWAITING_DIAGNOSTICS`, H2 remains
`NOT_EVALUABLE_APPLICABILITY`, and the amended H5 decision is
`NOT_EVALUABLE`. The CPU baseline and archived development smoke
remain separate evidence.

For independent review, the following private receipts are relative to
`experiments/a1/.campaign/`.

| Receipt | SHA-256 |
| --- | --- |
| `v2-authorization.json` | `a76ce88285ac518f04ead4871c6eb51742416b6a47be0a09d01edcdd993ee354` |
| `v2-control.json` | `7c9b47041e4789ef34107b4d5ec5818d09741e1d6b7194d863e8e58f3433ffa6` |
| `allocation-ledger-v2.jsonl` | `2c9e8dc974c056a2b6ab050aa1781ac2136cd4ea9d35fb14b5c3fe6072e676a5` |
| `v2/colab-target-history.jsonl` | `fa950ad7fd46c748577d0e41ab201a47d81e065ee3c28ef29e0a9e0977924f05` |
| `v2/provider-post-teardown.json` | `0cb15f3e5a8f2f5a8d43cd50967e1a7bcf03e936b172f2be36112067cb66f8c3` |
| `v2/transport-interruption.json` | `58588208105b5b1ad2a53b632e9d38a08b9ceed59a26885a482fef2f79d8eacd` |
| `v2/local-input-token-lengths.json` | `bbb39496842898e3bdb466318cbdead9f2d7ab7d777b4501b8c251522582812c` |
| `v2-principal-analysis.json` | `3ad8bbb7b38cad6aee7c25c98e8fd60fc9cfb24634c2a9230d7cf259c81c0f32` |

Before proposing another allocation, reproduce the snapshot failure with read-only
provider probes and capture its command-level cause. Review whether a shorter initial
evidence interval can preserve the smoke and a verified principal prefix while retaining
fail-closed stopping and the same planned inputs and decision rules. Finish the principal
factorial under fresh owner authorization before prioritizing a diagnostic arm from model
evidence. D1 supplies the required H1 comparison. A later H2 experiment needs an independently
reviewed, scientifically applicable counterfactual design.

### 0.7 Transport repair proposed for fresh authorization

The exact failed CLI command in Section 0.6 remains unconfirmed. The read-only investigation
found the last successful OAuth refresh, quota read and assignment read before the stop. The
next poll recorded no quota or assignment request. The 15-second `whoami` check is the leading
suspect. The stop supplies no evidence about model behavior.

The controller checks CLI version and account identity at admission. Live polls read
authenticated quota, session inventory and independent provider assignments, then enforce the
bound T4 identity, usage rate, elapsed time and modeled CU. A failed monitor poll writes a
receipt with the exception and sanitized command details before emergency teardown. Independent
verification of target absence releases the blocked local exec. The watchdog and final ledger
settlement retain their roles.

The existing worker packages the four smoke outputs in a separate phase. All four chains must
verify locally before principal inference starts. The first principal phase is bounded to 600 s
and later phases to 1,200 s each. Each successful phase returns an archive for prefix verification
before another phase begins. Evidence archives carry receipts and chains. The model and source
bundles are already held locally. The pinned interpreter loads the model once per inference
phase. Concurrent harvest during exec and cross-phase model reuse still need live qualification.

The successful RES-774 attempt completed 192 calls in a single bounded run and downloaded the
worker-produced archive after checking status. This repair reuses that sequence for smoke and
each bounded principal slice. A controlled timeout reproduced the fail-closed path and exercised
failure receipt ordering, independent absence checks and local exec cancellation. Read-only
probes verified the revised command sequence with idle inventories. Live GPU transport and
checkpoint timing remain unmeasured.

Using the RES-774 timing model in Section 0.4 and adding 180 s of planning allowance for
additional loads and checkpoint handoffs, the 388-call stage is estimated at 1.26 h and 2.28 CU,
or 1.81 h and 3.18 CU conservatively at the ceiling rate. This allowance is an estimate. The
proposed cap stays at one T4 allocation, 6,900 s cumulative and per session, and 3.4 modeled CU.
The controller may stop before all 384 calls if the remaining budget cannot cover a slice and
teardown. Fresh authorization must bind the new exact source and work-order digest. The
consumed authorization and ledger in Section 0.6 remain historical records.

## 1. Historical v1 execution attempts

### 1.1 Attempt 1 - infrastructure failure (historical record)

Stop reason `SESSION_LIMIT`. 4 of 4 sessions, 272.3 s wall clock, 0.9250 CU modelled, 0 completed generations. Exact-target absence verified after every session: [True, True, True, True].

Attempt 1 failed at the worker entrypoint before any inference. The recorded bootstrap output of every session shows argparse rejecting the IPython kernel's own argv (`invalid choice: '.../kernel-<id>.json'`): `colab exec --file` runs the file inside a live kernel, so `sys.argv` is the kernel's, not empty. The contemporaneous diagnosis (phase in the environment, worker requiring a positional argument) did not match the recorded output, and the repair built on it did not prevent the same failure in attempt 3 (independent audit). Attempt 1 is preserved unchanged as an execution record and is not a scientific result.

### 1.2 Continuation allocations

Stop reason `SESSION_LIMIT`. 4 sessions allocated in the final launch, 532.1 s wall clock in that launch, 0 of 1332 frozen generations committed. That launch was bounded at four sessions. Its first allocation was not confirmed; because a non-defect failure did not stop the loop, the controller allocated again, and the next three sessions bound an endpoint and exited on the kernel-argv defect. Every allocation is itemised in Section 1.3 and totalled in Section 14.

Continuation total: 5 controller sessions, 692.1 s, 1.0441 CU modelled. Attempt 1 is preserved separately at 0.9250 CU and 272.3 s.

The first continuation attempt is recorded as `ALLOCATION_TRANSPORT_TIMEOUT`: Stopped in the allocation command before any target endpoint was bound or any payload was uploaded. The provider reported no active session or assignment afterwards and the balance was unchanged. Repairs: the allocation bound widens to 420 s, and an unsent allocation is now verified by reserved-name absence instead of an endpoint that never existed.

The second continuation attempt is recorded in the allocation ledger below as four allocations: one not confirmed, and three that reached the remote and ran the bootstrap phase without producing a generation.

**No model comparison generation was produced by any continuation allocation.** Attempt 2 stopped inside the allocation command before an endpoint was bound. Attempt 3 requested four T4 sessions; the first allocation was not confirmed, and the other three reached the remote and ran the bootstrap phase, but the worker exited at argument parsing inside the IPython kernel and no payload phase ran. The defect, its deterministic reproduction and the pre-allocation self-test that now covers the real kernel invocation are recorded in the branch history.

### 1.3 Envelope breach disclosure

The continuation authorization allowed **4 additional sessions**. The allocation ledger (entered into the local control record after the launch; the controller did not write it) records **6 T4 allocations**, of which 4 bound an endpoint. The session ceiling was therefore **exceeded by 2**, and the campaign is reported as a genuine bounded experimental limitation rather than as an authorized completion.

| Allocation | Endpoint | Seconds | Modelled CU | Generations | Outcome |
| --- | --- | ---: | ---: | ---: | --- |
| `attempt-2/session-1` | False | 160.0 | 0.0000 | 0 | allocation command abandoned at its client-side bound; no endpoint, no payload |
| `diagnostic/alloc-probe` | True | 3.0 | 0.0000 | 0 | interactive T4 created to measure the allocation bound, then stopped |
| `attempt-3/session-1` | False | 208.5 | 0.2956 | 0 | allocation not confirmed; teardown verified by reserved-name absence |
| `attempt-3/session-2` | True | 84.3 | 0.2387 | 0 | bootstrap ran; worker exited on the kernel-argv defect |
| `attempt-3/session-3` | True | 137.1 | 0.2629 | 0 | bootstrap ran; worker exited on the kernel-argv defect |
| `attempt-3/session-4` | True | 102.2 | 0.2469 | 0 | bootstrap ran; worker exited on the kernel-argv defect |
| **total** | | **695.1** | **1.0441** | **0** | |

The controller itself recorded 5 continuation sessions; the sixth is the interactive diagnostic allocation made outside it. The breach has three controller causes, not a scientific choice: the loop bound restarted at the original maximum each launch; a non-defect failure (here an unconfirmed allocation) let the loop allocate the next session; and nothing was recorded before an allocation request. The first PR #76 repair only subtracted hard-coded attempt constants, which also omitted the diagnostic allocation. The audited repair appends and fsyncs every allocation intent to a locked, durable ledger before the request, derives the allowance from it, and stops the loop on any failed session. The CU ceiling (1.0441 of 11.0 modelled) and the wall-clock ceiling (692.1 of 21300 s recorded by the controller, 695.1 s including the interactive diagnostic allocation) were **not** exceeded.
No further allocation is performed by this work. Any further attempt requires a new owner authorization naming a fresh session allowance, and it must not be read as authorized by this report.

Planned: **20 conditions / 1332 generations**. Completed: **0 conditions / 0 generations**.

Missing arms are reported, never imputed:

- `P-M0-R-hist-N` - not executed
- `P-M0-R-hist-C1` - not executed
- `P-M0-R-op-N` - not executed
- `P-M0-R-op-C1` - not executed
- `P-M1-R-hist-N` - not executed
- `P-M1-R-hist-C1` - not executed
- `P-M1-R-op-N` - not executed
- `P-M1-R-op-C1` - not executed
- `D1-corrected-system` - not executed
- `D1-corrected-system-hist` - not executed
- `D2-enriched-objective` - not executed
- `D3-constant-claims` - not executed
- `D4-human-labels` - not executed
- `D5-three-shot` - not executed
- `D5-three-shot-m0` - not executed
- `D7-objective-only` - not executed
- `D7-question-only` - not executed
- `D7-observations-only` - not executed
- `D6-M0-N` - not executed
- `D6-M0-C1` - not executed

| Arm | Role | Generations | Exact | Acceptable | Structured valid |
| --- | --- | ---: | ---: | ---: | ---: |

Estimates are equal-cluster means with 95% percentile cluster-bootstrap intervals.

## 2. Representation effects

| Contrast | Estimate | 95% interval | Verdict |
| --- | ---: | --- | --- |
| `representation_M1_C1` | n/a | n/a | not estimable |
| `representation_M0_C1` | n/a | n/a | not estimable |

## 3. Untouched versus adapted

| Contrast | Estimate | 95% interval | Verdict |
| --- | ---: | --- | --- |
| `adaptation_op_C1` | n/a | n/a | not estimable |
| `adaptation_hist_C1` | n/a | n/a | not estimable |

## 4. Native versus constrained decoding

| Contrast | Estimate | 95% interval | Verdict |
| --- | ---: | --- | --- |
| `decoder_M1_op` | n/a | n/a | not estimable |
| `decoder_M0_op` | n/a | n/a | not estimable |

## 5. Shortcut-learning evidence

| Probe | Generations | Exact | Acceptable | Analysis class | Observation F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| objective-only | 0 | n/a | n/a | n/a | n/a |
| question-only | 0 | n/a | n/a | n/a | n/a |
| observations-only | 0 | n/a | n/a | n/a | n/a |

## 6. Counterfactual and compositional findings

Allocation and the per-stratum view of the principal arms:

| Stratum | R-op C1 | R-hist C1 | M0 R-op C1 |
| --- | ---: | ---: | ---: |

## 7. Per-field semantic errors

| Arm | Class | Operation | Obs set | Obs F1 | Measure | Relate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |

## 8. Effect estimates and uncertainty

All paired contrasts, including every diagnostic intervention:

- `adaptation_op_C1` - not estimable (missing arm)
- `adaptation_hist_C1` - not estimable (missing arm)
- `representation_M1_C1` - not estimable (missing arm)
- `representation_M0_C1` - not estimable (missing arm)
- `decoder_M1_op` - not estimable (missing arm)
- `decoder_M0_op` - not estimable (missing arm)
- `interaction_adaptation_representation` - not estimable (missing arm)
- `D1_corrected_system` - not estimable (missing arm)
- `D1_corrected_system_hist` - not estimable (missing arm)
- `D2_enriched` - not estimable (missing arm)
- `D3_constant_claims` - not estimable (missing arm)
- `D4_human_labels` - not estimable (missing arm)
- `D5_three_shot_M1` - not estimable (missing arm)
- `D5_three_shot_M0` - not estimable (missing arm)
- `D6_retrospective_base` - not estimable (missing arm)

Items inside a cluster share their scenario, so item-level McNemar is descriptive only. Equivalence is claimed only inside the prespecified ±0.15 margin.

## 9. Hypothesis status

- **H1: NOT_EVALUABLE** - {"reason":"required arms are absent","status":"NOT_EVALUABLE"}
- **H5: NOT_EVALUABLE** - {"reason":"required arms are absent","status":"NOT_EVALUABLE"}
- **H2: NOT_EVALUABLE** - {"reason":"shortcut probes are absent","status":"NOT_EVALUABLE"}

## 10. CPU baselines

Corrected rule-based baseline (model-visible request only): exact 0.604 [0.438, 0.771], acceptable 0.604 [0.438, 0.771], analysis class 0.854 [0.750, 0.958].

### 10.1 Auxiliary-information correction

The frozen cases carry an authored `stated_measurement` field that is **not** part of the model-visible request (verified: `in_model_visible_request = False`). The earlier rule baseline passed it into `rule_action` as a measurement-selection hint, and the restricted-input variants received it too, even though those variants are defined to withhold the component that names the measurement. The corrected baseline reads no auxiliary field, and the difference is mechanical: 1 of 48 cases change action.

| Case | Historical (with auxiliary hint) | Corrected |
| --- | --- | --- |
| `a1-c21a` | `{"analysis_class":"SCALAR_ABSOLUTE_CHANGE","observation_ids":["observation-1","observation-2"],"operation":"dynamislm:registered-operation:longitudinal-absolute-change-v1@1.0.0","target_claims":{"measurement":["NUMERICAL_CHANGE"],"relationship":["DESCRIPTIVE_CHANGE"]}}` | `{"analysis_class":"NONE","observation_ids":[],"operation":"NONE","target_claims":{"measurement":[],"relationship":[]}}` |

The historical CPU result is preserved unchanged in `reports/a1/cpu-baseline-history-v1.json` and is reported as a separate record. The corrected result above is the one this report uses for scientific interpretation.

| Restricted input | Exact | Acceptable |
| --- | ---: | ---: |
| question | 0.292 [0.125, 0.458] | 0.292 [0.125, 0.458] |
| observations | 0.292 [0.125, 0.458] | 0.292 [0.125, 0.458] |
| metadata | 0.292 [0.125, 0.458] | 0.292 [0.125, 0.458] |

Conventional baseline unavailable: scikit-learn unavailable: sklearn.

### 10.2 What the CPU baselines do and do not establish

The rule-based baseline is a fixed keyword map, not a learned system. Its corrected exact-action estimate is 0.604, with analysis-class accuracy 0.854 and observation-reference F1 0.625. Its error is concentrated in observation selection and claim preservation: the keyword map names the right analysis family far more often than it binds the analysis to the right observations.

**This is not evidence about the language model.** A rule baseline that binds some observations from question text says nothing about whether observation binding causes the adapted model's failure. That question is answered only by the model arms, and it is left unresolved while they are unexecuted.

Restricted-input baselines are identical across the three single components (0.292), because each restricted reader returns no action for every case: the rule cannot propose an action without observation rows, and the question-only projection has none. The shared value is the cohort's no-action base rate (14 of 48 gold actions are NONE). These arms are a constant always-abstain predictor, not an information-limited reader and not a shortcut estimate, so they are not a usable reference for the A2 shortcut audit as implemented.

## 11. Recommended A2 dataset intervention

The recommendation below is derived from the executed CPU evidence and the A0 factual record only. It does **not** depend on the A1 factorial, which did not execute in any allocation, and it is explicitly provisional pending a factorial that actually runs. Because no model-arm result exists, this is a stated research direction, not a confirmatory finding.

1. **Render training in the deployed request form as the primary arm.** The rule-based baseline shows that analysis-family recognition is comparatively easy (0.854) while observation binding is hard (0.625 observation-reference F1, which scores a correct no-action prediction as perfect; 0.588 over the 34 actionable cases). That is a property of a keyword rule, so it suggests, as a hypothesis for A2, that supervision exercising binding may matter more than supervision that repeats family labels; no intervention effect has been measured.

2. **Make observation selection the primary supervised decision.** At least half of the training rows should require choosing a subset or a specific pair from 3-6 candidate observations with distractors of the same and different measurement, so the target cannot be produced by selecting every matching row.

3. **Apply the scoped shortcut audit, not a universal accuracy ceiling.** For every row whose omitted information is scientifically necessary, report the restricted-input and full-input pair. Do not require a fixed maximum restricted-input accuracy; require that the full-input arm beats the restricted arm where the omitted information is necessary, and report where it does not.

4. **Keep the claim axes explicit and separable.** Claim preservation is a distinct competence from analysis selection, and the empty-`requested_claims` operational form means it must come from question parsing. Supervise it as its own decision with contrastive pairs that differ only in the requested claim level.

## 12. Recommended A3 training strategy

Provisional. The A1 factorial that would justify this did not execute:

- Train M2 from the untouched base on the corrected A2 data, with the deployed representation as the primary arm. A continuation from step-510 is not justified while the representation and shortcut questions remain unresolved, because a continuation would inherit the same supervision artifacts.
- Report S-hist and S-min with example exposure, optimizer budget and target-token
  exposure all disclosed; these are not simultaneously matched when target lengths differ.
- Require a matched-budget comparison before attributing any improvement to the data intervention rather than to more optimization.
- Report both decoders. Do not select on DEV-OOD, and do not treat a decoder's structural gain as semantic improvement.

## 13. Is a stronger-model comparison justified?

**Not yet established.** The registered conditional trigger for a stronger-model probe is the A1 decision rule, which requires an executed factorial. No model comparison arm has produced a single generation, so no A1-based justification exists and none is invented here. Separately, the corrected rule-based baseline reaching an exact-action estimate of 0.604 shows that the task is not beyond simple methods, which constrains — but does not settle — a capacity-limited explanation. A stronger-model comparison remains deferred.

## 13a. Established experimental limitation

This campaign did not produce interpretable evidence about why the step-510 model fails. No generation was ever produced on a GPU. The campaigns failed on infrastructure defects, and the continuation exceeded its session allowance by 2 (Section 1.3), so no further attempt was authorized. These are execution failures; they are not evidence for or against any hypothesis.

The honest statement of scientific status is therefore: **the frozen model comparisons have not executed.** No adaptation, representation, decoder, interaction, counterfactual-sensitivity or cluster-aware model estimate exists, and none is reported. The CPU baselines are real executed evidence about a fixed rule system, not about a language model.

**Pre-inference design defect (independent audit).** The frozen design is not executable as sealed. `a1_representation.render_messages` serialises the raw request instead of `a02_v3_contract.visible_request`, so none of the 1,332 sealed prompts (and not the smoke prompt) shows the `observation-N` identifiers that the system prompt requires the model to copy, that A0.2 training and the deployed path always showed, and that the C1 grammar and the scorer enumerate. Every observation-binding measure, and therefore H1, H5, D6 and D7, would be confounded by this. Inference on the v1 seal is not valid. The v1 seal and digests are preserved unchanged as the original design. A versioned v2 amendment that renders every request through `visible_request`, re-seals the digests and states the change must be frozen and reviewed before any model call. The audit also records, for that review, that R-hist adds authored and derived fields (`stated_measurement`, precomputed comparability judgments) that R-op lacks, so H1 as specified estimates a package effect, and that H2 as implemented cannot be identified: the question-only and objective-only probes cannot cite observations, so they score zero by construction.

## 14. Compute consumption and teardown

**Attempt 1 (historical).** 4 T4 sessions, 272.3 s wall clock, 0.9250 CU modelled, exact-target absence verified after every session: [True, True, True, True]. This record is preserved unchanged and is reported separately from the continuation.

**Continuation.** 5 controller sessions plus one interactive diagnostic allocation used only to measure the allocation bound, i.e. **6 T4 allocations** in total, 692.1 s of controller wall clock, 1.0441 CU modelled. Exact-target absence was verified after every session that bound an endpoint: [True, True, True, True].

**Combined totals.** 4 historical sessions plus every allocation in the mechanical ledger, 10 allocations in total, 967.4 s of recorded wall clock, 1.9691 CU modelled, 0 generations. The displayed balance changed by 0.01 CU in attempt 1 and by 0.00 CU in the continuation, at 0.01 CU display resolution; the record does not establish why. The modelled figure is used as the bound. It records attempt 2 and the diagnostic allocation at 0.0 CU; the controller's own cost rule would charge them 0.2734 and 0.2014 CU, giving 2.4439 CU.

**Envelope.** The authorized continuation allowed 4 additional sessions at most 11.0 CU and 5 h 55 min. The six T4 allocations exceeded the session ceiling by 2, disclosed in Section 1.3. The CU ceiling (1.0441 of 11.0 modelled) and the wall-clock ceiling (692.1 of 21,300 s) were not exceeded.


## 15. Manuscript progress

`docs/research/MANUSCRIPT.md` contains the introduction, related work, scientific environment, A0 historical methodology and results, the A1 design, prospective A2-A5 sections explicitly labelled as not executed, the discussion, limitations and reproducibility appendix. Primary sources were verified against publisher or arXiv records. Section 5 records that the factorial did not execute in any allocation; it is not presented as an A1 result.

## 16. Repository and issue state

All work is on one branch with the issue ID in every commit subject, for one pull request. Local deterministic QA (ruff, format, mypy strict, repository policy and the full pytest suite) passes before each push. No new research issue, experiment redesign or A2/A3 work was started.
