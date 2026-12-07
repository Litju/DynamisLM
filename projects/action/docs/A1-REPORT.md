# A1 - scientific failure diagnosis of the step-510 Action model

**Status.** Execution report for RES-832. Inference only; no weights were trained or
modified. Model-arm results are computed from committed generations and frozen gold;
CPU baseline results are computed from the frozen cohort and the frozen A0.2 training
split. Where an arm did not execute, that is stated and the arm is not imputed.

## 0. A1 v2 frozen protocol and execution

**v1 is not valid for inference.** Its renderer serialised the raw request, so none of the 1,332 sealed v1 prompts showed the model the `observation-N` identifiers that the system prompt, the C1 grammar and the scorer require. A0.2 training, the deployed path and RES-774 all showed them. The v1 seal, renderers and execution records are preserved unchanged. The audit established zero v1 evaluation generations. Sections 0.6 and 0.8 record the two authorized principal-stage attempts. Section 0.9 records the corrected-system D1 experiment.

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

### 0.8 Final owner-authorized Colab principal stage (29 November 2026)

The owner authorized one T4 allocation, with limits of 6,900 seconds cumulative and per
session and 3.4 modeled CU. The authorization bound clean source
`4b0db24647cbb591a9e8691f432fcb2716524d08`, work order
`d6e3da998e33051a4dbc5206d6e23fdb1727153641745800de45fcb1779e7ee4`, the principal-stage
manifest in Section 0.5, and the unchanged v2 call manifest and analysis plan. Admission
required zero assignments, zero usage and sufficient balance. The allocation ledger records
one intent and one settlement.

The controller locally verified all four GPU smoke chains before principal inference.
Separate archive replay confirmed the model identity, prompt tokens, generated token vectors
and termination. M0 native, M0 C1, M1 native and M1 C1 produced 61, 54, 55 and 55 tokens,
respectively, all ending at model EOS. Smoke used 61.058 s for model setup and 30.164 s
for generation. Peak host RSS was 6,414,577,664 bytes and peak CUDA reserved memory was
13,417,578,496 bytes. These development checks are excluded from the factorial.

The first three principal prefixes passed local verification before the next slice started.
The fourth worker slice returned successfully, but the final status exec timed out after
240 s. Its trace reported a lost Jupyter kernel connection. The controller recorded
`SESSION_FAILED`. Its recovery path downloaded and verified 384 principal chains and all
four smoke chains. A separate read-only download during the stalled status command was
byte-identical to the recovered archive. Independent replay verified that the final archive
extends the 303-call prefix and contains exactly 48 frozen cases in each of eight cells.
The frozen scorer returned `COMPLETE` for the scientific stage. The transport failure
ends Colab development under the current strategy.

| Principal slice | Added / cumulative calls | Runner s | Generation s | Model setup s | Mean output tokens | Download s | Checkpoint handoff s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 42 / 42 | 458.5 | 456.1 | 60.7 | 119.6 | 2.8 | 12.4 |
| 2 | 129 / 171 | 1060.2 | 1052.7 | 56.5 | 80.2 | 3.8 | 50.0 |
| 3 | 132 / 303 | 1063.5 | 1059.6 | 54.1 | 71.9 | 2.0 | 31.7 |
| 4 | 81 / 384 | 634.4 | 632.3 | 53.5 | 67.1 | 2.3 | 289.6 |

The first principal slice had a 600 s budget and the later slices a 1,200 s budget.
Runner time excludes model setup. Four principal model loads took 224.775 s total.
Peak host RSS was 6,958,059,520 bytes and peak CUDA reserved memory was 13,453,230,080 bytes.
Runner throughput was 0.1194 calls/s over 3,216.505 s. The 30,291 output tokens took
3,200.715 s to generate, or 9.46 tokens/s. Output lengths had median 80, nearest-rank
95th percentile 128 and range 47–128 tokens. Model EOS ended 362 calls and the token cap
ended 22.

The local process observer timed download and handoff at approximately 0.25 s sampling
resolution. Handoff spans runner exec exit through the next slice launch or, for the
last slice, stop initiation. The last handoff includes the status timeout and recovery.
Runner time exceeded generation time by 15.790 s, which includes prompt and commit work.
The worker did not measure disk sync independently.

The controller recorded 4,456.1 s through settlement and 2.2424 modeled CU. Colab CLI
history spans 4,108.016 s from creation to termination. A read-only snapshot shortly after
allocation showed 275.74 CU and 1.24 CU/h. The post-teardown snapshot showed 274.35 CU, zero
usage and zero active assignments. The displayed balance fell by 1.39 CU across these
observations. Both teardown and an independent inventory check verified exact-target absence.

#### Verified principal results

Each cell contains all 48 frozen synthetic cases. The table counts strict structural
validity, strict acceptable action, and the prospective semantic endpoint that also
credits one unambiguous complete recovered action.

| Cell | Structured valid | Strict acceptable | Semantic acceptable |
| --- | ---: | ---: | ---: |
| `P-M0-R-hist-eq-N` | 0/48 | 0/48 | 0/48 |
| `P-M0-R-hist-eq-C1` | 48/48 | 0/48 | 0/48 |
| `P-M0-R-op-N` | 47/48 | 0/48 | 0/48 |
| `P-M0-R-op-C1` | 48/48 | 0/48 | 0/48 |
| `P-M1-R-hist-eq-N` | 43/48 | 12/48 | 12/48 |
| `P-M1-R-hist-eq-C1` | 48/48 | 12/48 | 12/48 |
| `P-M1-R-op-N` | 47/48 | 5/48 | 5/48 |
| `P-M1-R-op-C1` | 48/48 | 5/48 | 5/48 |

Paired factorial effects are in percentage points with 95% cluster-bootstrap intervals
over 24 equally weighted scenarios. Directions are M1 minus M0, R-hist-eq minus R-op,
and C1 minus native. Strict and semantic acceptable effects were identical.

| Effect | Structured validity | Strict and semantic acceptability |
| --- | ---: | ---: |
| Adaptation | +22.40 [19.27, 25.00] | +17.71 [9.38, 27.08] |
| Representation | -26.56 [-28.65, -24.48] | +7.29 [1.04, 15.62] |
| Decoder | +28.65 [26.04, 31.77] | +0.00 [0.00, 0.00] |
| Adaptation × representation | +44.79 [40.62, 48.96] | +14.58 [2.08, 31.25] |
| Adaptation × decoder | -44.79 [-50.00, -38.54] | +0.00 [0.00, 0.00] |
| Representation × decoder | +53.12 [48.96, 57.29] | +0.00 [0.00, 0.00] |
| Adaptation × representation × decoder | -89.58 [-97.92, -81.25] | +0.00 [0.00, 0.00] |

The principal result gives a directional H1 estimate below the substantive threshold.
The adapted model produced 12/48 acceptable actions with R-hist-eq and 5/48 with R-op
under either decoder. The registered C1 difference is 14.58 points [2.08, 31.25], below
the prespecified 20-point requirement. The principal scorer records `AWAITING_DIAGNOSTICS`
because it lacks the D1 pair. D1 can test instruction robustness. It cannot change the
frozen primary estimate. See the [principal diagnosis](A1-PRINCIPAL-DIAGNOSIS.md) for
the detailed error analysis and remaining experiment plan. H2 remains `NOT_EVALUABLE_APPLICABILITY` under the
frozen swap amendment. H5 is `NOT_SUPPORTED_NO_STRUCTURAL_GAIN` under the prospective
rule. For adapted operational requests, C1 raised structural validity from 47/48 to
48/48 (+2.08 points, 95% interval [0.00, 6.25]). The lower bound was zero. Both decoders
had 5/48 semantically acceptable actions, with a paired 0.00 [0.00, 0.00] interval.
The degenerate interval did not establish practical equivalence under the frozen rule.

#### Evidence and next execution platform

The private receipts are relative to `experiments/a1/.campaign/`. The consumed authorization,
ledger and failure evidence in Section 0.6 retain their original bytes.

| Receipt | SHA-256 |
| --- | --- |
| `v2-transport-authorization.json` | `1b7e0759b7366b4ffada54dcae36972923c1a9e3a5c6dc0823a21603c5649cc7` |
| `allocation-ledger-v2-transport.jsonl` | `5fedd8b71f2688828990f3c41db3062cdb69c523fd34771ab31ad4e78750f4da` |
| `v2-transport/control.json` | `bf17f13a0da620c4438c4f096b1f9c2a2cdd2b59ed368c540616b95cbbbf1b9c` |
| `v2-transport/evidence-v2-0-1.tar` | `ed563c2af30d68e08f77d1fb1b8b677f92008d17ffec7b5fd831d00cd1484a27` |
| `v2-transport/evidence-v2-0-2.tar` | `892f2f04d02660c90c725bc77a948cf0efc3de5e8ff3c0aec90b1d71fdac1c79` |
| `v2-transport/evidence-v2-0-3.tar` | `a962f15decaaa27a8d124ad873f0ca6c3d69bd5424e7abad1bd15a84b7fe9127` |
| `v2-transport/evidence-v2-0-4.tar` | `a21bc2b52374bee9f2f585fc52721148287498746f5d1a399b1501d08ac7fead` |
| `v2-transport/evidence-v2-0-5.tar` | `f74d0deb0d0a5907f213d22404b04394f99b7f9dad431fc9bcc071034aa9e130` |
| `v2-transport/independent-smoke-verification.json` | `3b3486edc1c1cc9edeaae1e475840d73630301e9c21b87994859cf45bd0a2835` |
| `v2-transport/manual-final-verification.json` | `943ebcd2e78c8555bb1cd79dbd578ca0cc747827a799c650e5398fdb895838da` |
| `v2-transport/verified-run-telemetry.json` | `6d4546ebcf279ecdccf77f9f980496db1e86e19878c907ebc20de03711a0a8bf` |
| `v2-transport/local-checkpoint-observer.jsonl` | `fccfbf7e26a91bc1445007dded42964c9e416c7f2fd5aa952102c234ccf36920` |
| `v2-transport/provider-accounting.json` | `edb47939b1f585685d96f26d5616fb55f92edcce48cf5b7c53afa60fae4d4e83` |
| `v2-transport/provider-post-teardown.json` | `5dae24fa02fb79bb374534c1511cd1b4c66229538b710fa4384ad3232720b3a8` |
| `v2-transport/colab-target-history.jsonl` | `3e67af457e42ecff5f2cc0406449c902d2060dc71035fa5b3a0b840448450c8c` |

At principal closeout, the proposed platform for separately authorized work was a standard Compute Engine Linux VM
(`n1-standard-8`, 8 vCPUs, 30 GB host RAM) with one 16 GB NVIDIA T4 and a 100 GB persistent disk for
bundles and evidence. Qualify the pinned CUDA 13.0 runtime on an R580 or newer driver.
[Compute Engine N1 GPU configurations](https://docs.cloud.google.com/compute/docs/gpus/).
[NVIDIA CUDA 13.0 compatibility](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/).

Run the pinned worker over SSH as a supervised Linux process. Write chain checkpoints
to persistent disk, copy each archive independently, and replay it locally before another
slice. Set a worker deadline and a provider-enforced VM stop with teardown margin.
Admission requires verified quota, a provider-specific cost ceiling and fresh owner
authorization for a named workload. The frozen corrected-system D1 pair is a 96-call
proposal for a future H1 decision. Use the verified principal evidence for its existing cells.
[Compute Engine runtime limits](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime).

### 0.9 Corrected-system D1 on one Colab T4 (30 November 2026)

The authorized `RES-832-D1-Colab-Drive-v1` run completed four development-only smoke
generations and exactly 96 frozen D1 generations. The Colab CLI ran the prepared
notebook's staged commands with the pinned worker and payload. The CLI transferred
each archive to the local host, which saved it to private Drive and verified the
downloaded Drive copy. A launcher error before D1 inference was corrected on the
same assignment. The live rate was 1.24 CU/h. Verified release took 1,673.2 s
(27 min 53 s) from the allocation request. Colab displayed 274.35 CU before and
273.86 CU after release, with zero active assignments after teardown. The run used
existing entitlement.

The existing local verifier accepted all four smoke token vectors against the
archived GPU receipts before D1 began. It verified the sealed case order, prompts,
runtime and generation evidence for both D1 checkpoints, including exact chain
prefix extension. The per-slice generation receipts recorded 53 and 43 new calls.
The local replay of the principal archive again confirmed all 384 observations.

| Private receipt | Verified coverage | SHA-256 |
| --- | --- | --- |
| `work-order.json` | 48 cases per D1 arm | `4c8eefd3ad66b88dde536ce99070e45a0a0bbdf866fdfa2aa5390d678a796e00` |
| `smoke.tar` | 4 development calls, 0 D1 calls | `1571f7a972881981d52f14acb60d9d02369c29b809a27510e7d1a823bb3c2b7e` |
| `d1-01.tar` | 53 D1 calls (5 R-hist-eq, 48 R-op) | `92f19a7d80257c66cf32d557a680b8ff29bc512c9e17992221c7286e6a42f6f5` |
| `d1-02.tar` | 96 D1 calls (48 per arm) | `f741ccaae173101510fee8b01b5b556d0d7778449eab9ce3e5ca1890af3fc2fa` |

With the corrected instruction, M1 and C1 produced **11/48 acceptable actions on
R-hist-eq and 2/48 on R-op**. All 96 actions parsed. Per-arm exact and prospective
semantic acceptable counts matched strict acceptable counts. Ten case pairs were
acceptable only on R-hist-eq, one only on R-op, one on both and 36 on neither.
The within-session R-hist-eq minus R-op effect was **+18.75 percentage points**
(95% paired cluster-bootstrap interval **[+6.25, +33.33]**, 48 cases in 24 scenario clusters).

The instruction comparisons below pair the same cases and hold the representation
fixed across the earlier principal session and D1. Intervals resample the same 24
scenario clusters, so they describe case-level uncertainty within these two observed
sessions.

| Representation | S-hist principal | S-corrected D1 | Paired change, pp [95% interval] | Changed parsed actions |
| --- | ---: | ---: | ---: | ---: |
| R-hist-eq | 12/48 | 11/48 | −2.08 [−6.25, 0.00] | 3/48 |
| R-op | 5/48 | 2/48 | −6.25 [−12.50, 0.00] | 15/48 |

The observed representation gap widened by 4.17 points [0.00, 10.42]. The instruction
change coincided with the session change. The design lacks within-session instruction
controls and replicated sessions, so the observed changes cannot isolate an instruction
effect or an instruction-by-representation interaction. The smoke gate establishes
parity on the four fixed development calls.

The frozen scorer records H1 as **`DIRECTIONAL_NOT_SUBSTANTIVE`**. The corrected-system
contrast remained positive. The unchanged primary historical-system estimate was
+14.58 points [+2.08, +31.25], below the prespecified +20-point threshold. This
diagnostic concerns step-510 with C1 on the 48 frozen synthetic cases.

### 0.10 Three-shot D5 on one Colab T4 (1 December 2026)

The approved proposal `fb051b99368102ccb478acfb79047a470fa5d7f86d4620d6aec6b3ab8ab1637a`
bound source `ca54babc71d3f5648edd253f5551d8a0ecbe58fa` and work order
`2542524a543b2853679263913399f33ec6a431b23af14a14ea2572779fad1e5d`.
The Colab CLI used one T4 under existing entitlement. Four development smoke
generations matched the archived GPU token vectors locally before scientific
generation. The worker then completed the frozen M1 block and M0 block with
48 calls each. Each private Drive checkpoint passed byte-for-byte readback,
local replay and, where applicable, exact chain-prefix comparison.

| Private archive | Cumulative D5 calls | SHA-256 |
| --- | ---: | --- |
| `smoke.tar` | 0 | `bb1ce12f7267a8dba5625c89560db33ddbfd3e1caef924d1a440c04e038959d4` |
| `d5-01.tar` | 53 (48 M1, 5 M0) | `95b698c8592a81b607f663f99813c6acb7cefccabef3b3026e54ee03530c3f73` |
| `d5-02.tar` | 96 (48 M1, 48 M0) | `847a47426da475a0960ce6d6e7396bfbed165da64a2b54089eb561c8d0551aea` |

Local replay confirmed 48 byte-identical paired model inputs with R-op, S-hist,
C1 and three fixed exemplars. D5 used 2,419–2,719 input tokens per generation.
The two scientific slices recorded 611.430 s and 519.191 s of generation for
53 and 43 new calls. Maximum CUDA-reserved memory was 14,858,321,920 bytes
(13.84 GiB). All 96 scientific generations stopped at model EOS.
Verified release took 1,829.5 s from the allocation request, within the 6,000 s
cap. The modeled upper-bound use was 1.0386 CU at 1.65 CU/h plus the 0.20 CU
reserve, within 2.95 CU. The observed live rate was 1.24 CU/h. The displayed
balance fell from 273.86 to 273.32 CU, with zero active assignments after release.

| Model | Parsed | Exact | Strict acceptable | Prospective semantic acceptable |
| --- | ---: | ---: | ---: | ---: |
| M0 untouched | 48/48 | 11/48 | 11/48 | 11/48 |
| M1 step-510 | 48/48 | 4/48 | 4/48 | 4/48 |

The paired **M1-minus-M0 effect was −14.58 percentage points** (95% paired
cluster-bootstrap interval **[−27.08, −2.08]**, 48 cases in 24 scenario clusters).
M0 alone was acceptable on eight cases and M1 alone on one. Both were acceptable
on three and neither on 36. The independent local arithmetic reproduced the frozen
estimate and interval. This comparison applies to the paired cases, fixed exemplars,
fixed block order and one session.

For context, the earlier principal R-op C1 zero-shot cells scored 0/48 for M0
and 5/48 for M1. The observed changes were +22.92 and −2.08 points respectively.
Shot count and session changed together across stages. These differences cannot
identify a causal few-shot gain, and the interval above resamples cases grouped
by scenario rather than GPU sessions.

### 0.11 Scientific closeout and A2 handoff

The scientific review confirmed both earlier archive digests and all 480 preserved
observations. D5 replay checked the sealed assignment, prompts and tokens, termination
and complete coverage. It reconciled fresh generation counts per slice and per model.
An independent computation reproduced the paired estimate and interval. Tests against
temporary copies rejected rehashed changes to decoded text and model assignment, plus
a torn chain tail. The published record contains aggregate results and archive digests.

The final scope is 576 executed and 1,204 deferred of 1,780 sealed scientific
calls. H1 is `DIRECTIONAL_NOT_SUBSTANTIVE` and H5 is
`NOT_SUPPORTED_NO_STRUCTURAL_GAIN`. H2 remains `NOT_EVALUABLE_APPLICABILITY`.
The D7 swap changed the stated measurement or ordered observation contract on
47/130 pairs. The other 83 lack demonstrated joint applicability. The existing
CPU census supports a narrow synthetic class contrast across six families and
a four-family common field-specific subset. It does not qualify the full H2
estimand, the nuisance transformation or complete abstention. The historical
swap and its qualification limitations stay in the record.

| Deferred scope | Calls | Scientific disposition |
| --- | ---: | --- |
| D2 enriched objective | 48 | Added objective content needs a trusted source and a serving decision. It changes the information available to the model. |
| D3 constant claims | 48 | A populated constant claim field changes the deployed contract and could introduce a default. A2 instead supervises complete claim inference from the request. |
| D4 human labels | 48 | The isolated label-rendering intervention needs a deployment decision about replacing registry labels. |
| D6 exposed retrospective cohort | 192 | The RES-774 cohort is exposed and cannot qualify transfer or serve as independent A2 evidence. |
| D7 full, restricted and swap controls | 820 | Applicability, independent family breadth and a prespecified paired-gold analysis are unresolved. The incomplete probe inventory cannot decide H2. |
| D8 enriched history | 48 | The supplied measurement and comparability fields test serving assistance. Both need independently qualified sources before that intervention is warranted. |

The proposed stronger-model probe is outside the sealed inventory. A2 prioritizes
complete abstention, joint claim preservation, temporal and subset selection,
contrastive and compositional supervision, and the exact deployed representation.
D5 favors using untouched M0 as the primary initialization for any later authorized
A3 training and retaining a three-shot baseline where context permits. Python owns
generation, scoring and scientific execution. Lean verifies the bounded reference
and action contracts. Independent adjudication and split validation remain A2 gates.
[A2 intervention specification](PROGRAM.md#res-833-a2-intervention-specification).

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

## 2. Historical v1 representation effects

Sections 2–6 and 8–9 retain the v1 execution record. Section 0.8 reports the v2 principal results.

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

Verified v2 principal cells, scored on all 48 cases per cell. The values are item means.
Failed strict parses contribute zero to these fields.

| Arm | Class | Operation | Obs set | Obs F1 | Both claim axes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P-M0-R-hist-eq-N` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `P-M0-R-hist-eq-C1` | 0.542 | 0.729 | 0.500 | 0.645 | 0.271 |
| `P-M0-R-op-N` | 0.542 | 0.562 | 0.500 | 0.627 | 0.333 |
| `P-M0-R-op-C1` | 0.562 | 0.729 | 0.500 | 0.648 | 0.333 |
| `P-M1-R-hist-eq-N` | 0.625 | 0.604 | 0.417 | 0.548 | 0.542 |
| `P-M1-R-hist-eq-C1` | 0.729 | 0.688 | 0.521 | 0.652 | 0.562 |
| `P-M1-R-op-N` | 0.771 | 0.729 | 0.521 | 0.642 | 0.333 |
| `P-M1-R-op-C1` | 0.792 | 0.750 | 0.542 | 0.662 | 0.333 |

## 8. Historical v1 effect estimates and uncertainty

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

## 9. Historical v1 hypothesis status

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

**This is not evidence about the language model.** A rule baseline that binds some observations from question text says nothing about whether observation binding causes the adapted model's failure. The v2 field scores in Section 7 describe model performance on this cohort. They leave the source of the earlier operational failure unresolved.

Restricted-input baselines are identical across the three single components (0.292), because each restricted reader returns no action for every case: the rule cannot propose an action without observation rows, and the question-only projection has none. The shared value is the cohort's no-action base rate (14 of 48 gold actions are NONE). These arms are a constant always-abstain predictor, not an information-limited reader and not a shortcut estimate, so they are not a usable reference for the A2 shortcut audit as implemented.

## 11. Recommended A2 dataset intervention

These provisional recommendations predate the v2 model results. The final scientific
dispositions and A2 intervention specification are in Section 0.11.

1. **Render training in the deployed request form as the primary arm.** The rule-based baseline shows that analysis-family recognition is comparatively easy (0.854) while observation binding is hard (0.625 observation-reference F1, which scores a correct no-action prediction as perfect; 0.588 over the 34 actionable cases). That is a property of a keyword rule, so it suggests, as a hypothesis for A2, that supervision exercising binding may matter more than supervision that repeats family labels; no intervention effect has been measured.

2. **Make observation selection the primary supervised decision.** At least half of the training rows should require choosing a subset or a specific pair from 3-6 candidate observations with distractors of the same and different measurement, so the target cannot be produced by selecting every matching row.

3. **Apply the scoped shortcut audit, not a universal accuracy ceiling.** For every row whose omitted information is scientifically necessary, report the restricted-input and full-input pair. Do not require a fixed maximum restricted-input accuracy; require that the full-input arm beats the restricted arm where the omitted information is necessary, and report where it does not.

4. **Keep the claim axes explicit and separable.** Claim preservation is a distinct competence from analysis selection, and the empty-`requested_claims` operational form means it must come from question parsing. Supervise it as its own decision with contrastive pairs that differ only in the requested claim level.

## 12. Recommended A3 training strategy

Provisional strategy recorded before the v2 principal results. A training decision still depends on an A2 evaluation.

- Train M2 from the untouched base on the corrected A2 data, with the deployed representation as the primary arm. A continuation from step-510 is not justified while the representation and shortcut questions remain unresolved, because a continuation would inherit the same supervision artifacts.
- Report S-hist and S-min with example exposure, optimizer budget and target-token
  exposure all disclosed; these are not simultaneously matched when target lengths differ.
- Require a matched-budget comparison before attributing any improvement to the data intervention rather than to more optimization.
- Report both decoders. Do not select on DEV-OOD, and do not treat a decoder's structural gain as semantic improvement.

## 13. Is a stronger-model comparison justified?

Comparative capacity remains unresolved. The v2 principal stage compares one base and its
adapter. It yields 12/48 acceptable adapted cases in the historical-equivalent representation
and 5/48 in the operational representation. The registered decisions in Section 0.8 retain
their prospective evidence requirements.

## 13a. Experimental limitations

Historical v1 campaigns produced zero verified model generations and exceeded the
continuation allocation limit by two (Section 1.3). The first v2 attempt also returned zero
verified generations (Section 0.6). The final v2 principal results apply to the frozen
synthetic cohort. They leave the source of the historical A0 performance gap unresolved.

**Historical v1 pre-inference design defect (independent audit).** The v1 design is not executable as sealed. `a1_representation.render_messages` serialises the raw request instead of `a02_v3_contract.visible_request`, so none of the 1,332 sealed prompts (and not the smoke prompt) shows the `observation-N` identifiers that the system prompt requires the model to copy, that A0.2 training and the deployed path always showed, and that the C1 grammar and the scorer enumerate. Every observation-binding measure, and therefore H1, H5, D6 and D7, would be confounded by this. Inference on the v1 seal is not valid. The v1 seal and digests are preserved unchanged as the original design. A versioned v2 amendment that renders every request through `visible_request`, re-seals the digests and states the change must be frozen and reviewed before any model call. The audit also records, for that review, that R-hist adds authored and derived fields (`stated_measurement`, precomputed comparability judgments) that R-op lacks, so H1 as specified estimates a package effect, and that H2 as implemented cannot be identified: the question-only and objective-only probes cannot cite observations, so they score zero by construction.

## 14. Compute consumption and teardown

**Attempt 1 (historical).** 4 T4 sessions, 272.3 s wall clock, 0.9250 CU modelled, exact-target absence verified after every session: [True, True, True, True]. This record is preserved unchanged and is reported separately from the continuation.

**Continuation.** 5 controller sessions plus one interactive diagnostic allocation used only to measure the allocation bound, i.e. **6 T4 allocations** in total, 692.1 s of controller wall clock, 1.0441 CU modelled. Exact-target absence was verified after every session that bound an endpoint: [True, True, True, True].

**Historical v1 combined totals.** 4 historical sessions plus every allocation in the mechanical ledger, 10 allocations in total, 967.4 s of recorded wall clock, 1.9691 CU modelled, 0 generations. The displayed balance changed by 0.01 CU in attempt 1 and by 0.00 CU in the continuation, at 0.01 CU display resolution; the record does not establish why. The modelled figure is used as the bound. It records attempt 2 and the diagnostic allocation at 0.0 CU; the controller's own cost rule would charge them 0.2734 and 0.2014 CU, giving 2.4439 CU.

**Envelope.** The authorized continuation allowed 4 additional sessions at most 11.0 CU and 5 h 55 min. The six T4 allocations exceeded the session ceiling by 2, disclosed in Section 1.3. The CU ceiling (1.0441 of 11.0 modelled) and the wall-clock ceiling (692.1 of 21,300 s) were not exceeded.


The two v2 principal-stage attempts are recorded separately from the historical v1 totals above.
The first used 1,727.8 controller seconds and 0.992 modeled CU. The final one used
4,456.1 controller seconds and 2.2424 modeled CU. Together the two v2 ledgers recorded
6,183.9 controller seconds and 3.2344 modeled CU. The verified four smoke chains and
384 principal chains came from the final principal-stage allocation. Sections 0.9 and 0.10
record and account for the separately authorized D1 and D5 diagnostic allocations.

## 15. Manuscript progress

`docs/research/MANUSCRIPT.md` contains the introduction, related work, scientific environment, A0 historical methodology and results, the A1 design, prospective A2-A5 sections, the discussion, limitations and reproducibility appendix. Section 5 records the verified principal, D1 and D5 results.

## 16. Repository and issue state

RES-832 uses one mission branch and PR #76. The verified A1 closeout provides the
handoff to RES-833. A2 implementation belongs to its own mission branch.
