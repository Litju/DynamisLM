# RES-1094 · What changed by update 57?

**Keep untouched Qwen3-4B-Instruct-2507.** The [registered HARM decision](PROGRAM.md#res-1092-result)
stands. On this development set the adapter learned to issue executable calls
and usually chose to decline, even on applicable cases. Repetition prevented
many explanations from finishing. With the same adapter, rounding the base weights through NF4 reproduced
two selected repeating prefixes under reference decoding. The data do not identify a unique training
cause. No new training, GPU allocation, spending, reserve access or candidate.
This audit used 0 GPU and 0 CU.

## Ranked findings

Rank reflects the impact on interpreting this checkpoint. Reproductions use
the private files below. A rejected explanation is limited to the checks shown.

| Rank and severity | Explanation | Evidence and limit |
| --- | --- | --- |
| 1 high · CONFIRMED | A change of default accounts for much of the planning gain | Of readable plans including repairs, 75 of 91 decline. Correct plans fall from 24 to 9 on applicable cases. Nine successes rule out a constant policy. See D. |
| 2 high · CONFIRMED | Repetition blocks completion. NF4 changes onset on two probes | A records 43 native, 30 supplied-receipt and 43 autonomous explanation loops at the limit. Planner loops affect another 37/40 episodes. HF repeats with NF4 on L and N, while FP16 stops. See C. Completed wrong answers also remain. |
| 3 high · CONFIRMED | The gate tests many lessons before exposure | B finds 16/24 exact direct rows absent. The exposed subset also regresses. This invalidates an interpretation of the gate as recall of 24 seen lessons, without reversing the stop. |
| 4 high · CONFIRMED | Budget and scoring affect the apparent gain and harm | See paired sensitivities below. Applicable synthesis still loses ten successes when refusal wording is irrelevant. |
| 5 high · REJECTED | Wrong adapter, missing terminal supervision or skipped updates explain the result | Byte, tensor, schedule, label and small loss checks agree. The original live T4 base and per-token scores cannot be reconstructed from receipts. |
| 6 high · UNRESOLVED | Template frequency, token weighting, clipping, dose or order caused decision collapse | Only one order and early checkpoint. Both decisions were taught. A scale change at inference cannot isolate how the weights were learned. |
| 7 medium · UNRESOLVED | A shared cause explains every earlier failure | Earlier tasks include unadapted controls, different recipes and different gates. See cross-run evidence. |

## A and B · Chain of evidence and exposure

Carbon's retained verification covers all 64 manifest entries, the release and
all five reported hashes. Source was `1a0c82b597cb38c24bc98b5e53358a0f531491e5`.
Replay on merged `806efaf3d09743addac7963827bca8dd62f13983` correctly refused
the changed admission file after revocation. The isolated run-source checkout
replayed HARM. Altered copies of a reply, receipt and ledger were each rejected.
The six T4 stages recorded one package set. The audit recovered 1,853 turns in
1,324 slots across baseline, screen, foundation, fresh and retained arms. The
turn ledger joins attempts to episode grades. A grade on a later answer gives
no credit to an earlier call.

| Artifact | SHA-256 |
| --- | --- |
| Run manifest | `eb98a1a5a8306a8a658b255ade3e7d9c19884ab5034e8a3c32b696b9fd9ef0c1` |
| Charter | `e486dcc51da5affb7c961eb46759036ab661a6dc6cfcbb29fe6410d75f28294c` |
| Ledger | `0e2daceccc8233006124483868c26eb24df58446e4b96fe69757c36ca0928530` |
| Metrics | `2c044fd810c9174d023298d98b929671bb45747865c696eec5c918194fd37e5c` |
| TRAIN parquet | `892f448343537f255e5db34b725d6fc601dad605e24adea6f13b62026fc55fd2` |
| Joined checkpoint | `7ce4e1d7815735b965a3e2d4a4aede33d75fa47cdd2a654314bbee7a84cb2883` |
| Named adapter tensors | `bbddc7570c0a8265c889fda87d86f5b876fe1ff17bb1c17a1eae60623a7e7d03` |

The weights-only load recovered 504 finite FP32 tensors, 252 rank-eight pairs
across 36 layers, no zero B, scale 16/8. Layer Frobenius norms of the scaled
updates ranged from 0.242 to 0.423. All 504 optimizer steps were 57 with finite
state. The frozen-base digest comes from training receipts. No T4 memory image
survives. All 57 gradient norms exceeded the clip threshold (1.09–4.61).
Loss ranged from 1.27 to 3.69. After six warmup updates the cosine schedule
peaked at 2e-5 and was still at 1.76e-5 at the stop. No later dose was observed.

The seed-1086 schedule agrees position by position with receipts for 456
distinct rows of 1,820. All 1,820 masks passed including the terminal 151645
and excluded erroneous turns. On six consumed examples the tiny shifted CE
check differed by at most 1.43e-6 with zero observed gradient difference.
Token-normalized accumulation gives longer targets more weight within a group.

| Objective | Consumed rows | Supervised tokens | Consumed share | Full share |
| --- | ---: | ---: | ---: | ---: |
| Tools | 182 | 18,773 | 44.66% | 47.83% |
| Reasoning | 141 | 11,958 | 28.45% | 26.52% |
| Decisions | 44 | 4,423 | 10.52% | 8.45% |
| Knowledge | 50 | 3,589 | 8.54% | 7.62% |
| Retention | 39 | 3,292 | 7.83% | 9.58% |

Of 42,035 supervised tokens, 37,128 were final turns and 4,907 earlier turns.
Final lengths ranged from 6 to 177 (median 76). There were 675 supervised
end tokens, 262 number-masked final templates and one supervised turn with
a five-word sequence occurring at least three times. No divergent target for
the same serialized tools and message prefix among 660 distinct prefixes.
Paraphrase conflicts remain possible.

Of 309 comparison lessons, 167 end in refusal and 142 in change. The latter
cover 64 decreases, 23 ties and 55 increases. Subjects split 147/162 and the
eight ordered visit pairs range from 22 to 53. Direct and repair calls contain
90 declines and 69 changes versus 336 each in the full release. This modest
skew could reinforce a default. It cannot establish causation or account for
the magnitude of the behavioral skew by itself.

Every taught control had a consumed example of the same lineage and validity.
Only nine had an identical cell and nine an identical prompt in any mode.
Eight had their direct row (five valid, three refused). Across exact and
reworded planning and synthesis, these eight went from 15/32 to 11/32,
the other sixteen from 29/64 to 30/64. Exposure was neither randomized nor
balanced. The registered overall change is −3/96.

## C · Serving and decoder tests

**Recovery.** Carbon's task 160 logged loading, attachment and entry into
disabled/zero checks. It had only end-of-run writes. The 900-second notice
reported a live process. The CLI logged shutdown at 05:18:44 UTC, without a
Python traceback or child exit status. WSL's boot counter showed zero OOM
kills. A memory-pressure journal entry at 04:48 predates this job. Parent
shutdown is plausible. Neither a kill signal nor OOM is established. No
completed C diagnostic was recoverable from that process.

**Method.** A tiny random two-slot fixture matched HF generation through
compaction before real inference. Verified all three weight shards at Qwen
revision `cdbee75f17c01a7cc42f958dc650907174af0554`, the template digest,
and the initial prompt token hashes against the receipts. One CPU model at
a time, inference mode, eight threads, PyTorch 2.7.1, Transformers 4.57.3,
PEFT 0.17.1. The named, shape-checked adapter matched the training digest
after attachment. Each result was flushed and atomically renamed outside
Git. The BF16 base used the snapshot dtype. Peak process RSS was 10.84 GiB
within 13 GiB WSL RAM. Some pages swapped. The four real CPU processes
ran sequentially from 05:23 to 08:43 UTC including gaps.

The smaller panel was selected from retained results and frozen before
inference. L and S are refused and applicable synthesis/1 and /0. N is
applicable native/0. A and R are applicable and refused autonomous/16 and
/17, first turn. L and N looped historically. Carbon's draft mislabeled
native/1 and synthesis/24 as loops, both action prompts as cut and taught/0
as consumed. The records show EOS on those four turns and no direct exposure
for taught/0. Use the new panel and exposure ledger. No fresh holdout.

**BF16.** Token positions below start at one. On L and A, disabled and
zero-scale outputs matched the untouched base for eight steps each,
including hashes over the full next-token logits after any mask. Enabled
outputs diverged at tokens 3 and 4 respectively. At scales 0 (untouched),
0.25 and 0.5, L reached 96 and A returned a typed change at 33. Full scale
ended L at 37 without both readings and omitted the tool name on A and R.
The action words alone were appropriate, but neither call was valid.

| Full scale, 96-token cap | L | S | N | A | R |
| --- | --- | --- | --- | --- | --- |
| HF greedy | 37 missing readings | 58 pass | 67 pass | 21 malformed | 22 malformed |
| Sample 1094 | 96 cut | 95 pass | 89 pass | 22 malformed | 22 malformed |
| Sample 1095 | 96 cut | 96 cut | 96 pass at EOS | 25 correct | 22 malformed |

Sampling used the pinned generation settings (0.7 temperature, 0.8 top-p,
20 top-k), resetting each seed per prompt. One sampled S cut repeated a
five-word span three times without three contiguous identical token cycles.
These two seeds do not show a reliable remedy. The historical first-turn
cut on autonomous/0 ended with a correct disabled-base call at 33 on CPU.
The same stream therefore fits 96 and 224. At 32 the terminator is missing.
A larger T4 budget's effect remains unknown.

**Decoder sensitivity.** Removing the call-token mask changed no L tokens.
Uncached full prefixes agreed on the first four greedy tokens, though the
logit hashes first differed at step two. HF cached L chose “before” at step
12 by 0.125. The custom single slot chose “then” and ended at 31. At the
common prefix, full recomputation, grouped attention with dynamic cache and
grouped attention with slot cache all tied at 21.0 for both words. Two slots
with S removed at step eight and L moved into its place matched HF until
step 22, another HF tie, and ended L at 31. Batch and compaction together
changed the trajectory. This comparison cannot assign the difference to
the move. All three refusals missed the readings. Exact decoder parity is
rejected here. Cache corruption has no positive evidence from this probe.

**Loop onset versus continuation.** Neither historical loop began under
BF16 HF greedy. As a follow-up, supply the first 100 re-tokenized tokens
of each historical response and ask HF to continue. Both full and disabled
models repeated identical cycles throughout 64 tokens (period 12 on L,
10 on N). Thus neither the custom cache nor an active adapter is required
to sustain a loop once established. No original T4 token IDs or logits
survive. Re-tokenized text changes the input. It cannot recover the original T4 state.

On L transcript tokens 51–140 the greedy matches rose from 85 to 88 of 90
and mean token log probability from −0.248 to −0.111 with scale 0 to 1.
Maximum EOS log probability stayed below −13. On compact reference answers
the opposite stopping behavior was available.

| Teacher-forced target | Content NLL, 0 → 1 | Terminal EOS log probability, 0 → 1 |
| --- | ---: | ---: |
| L | 5.616 → 1.294 | −0.0167 → −0.000075 |
| S | 3.476 → 1.010 | −0.333 → −0.00272 |

Given a fixed arguments-first call prefix, summed log probability of
`change` minus `decline` including the closing quote and comma fell from
15.31 to 2.44 nats on A and 14.13 to 2.06 on R. This includes both tokens
of `decline`. Both margins remain positive. A forced prefix does not
predict free generation or estimate a training-data effect.

**NF4 changed the result.** The local bitsandbytes 0.48.2 CPU fallback
worked. A 2560 × 9728 projection took about 0.30 seconds for one warm token
with repeated dequantization. Instead, after the FP16 arm, round each of
the same 252 base projections through NF4 once (64-value blocks, no double
quantization, 128 rows at a time). Retain dequantized FP16 values in place.
A small fixture matched whole-matrix dequantization and bitsandbytes forward
at one and sixteen positions. Adapter weights remain FP32. This isolates
weight rounding within CPU inference. It does not reproduce CUDA kernels,
the training-time base or all T4 generation conditions.

| Full adapter, HF greedy | FP16 | NF4-rounded FP16 | First different token and respective margins |
| --- | --- | --- | --- |
| L | EOS 37, missing readings | Repetition at 96 | 11, 0.328 / 0.719 |
| N | EOS 73, endpoint passed | Repetition at 96 | 4, 0.109 / 1.453 |
| A | EOS 21, malformed change | EOS 26, executable false decline | 8, 0.141 / 0.359 |
| R | EOS 22, malformed decline | EOS 26, correct decline | 20, 1.297 / 4.797 |

NF4 matched all 497 and 509 generated characters of L and N to the
corresponding historical prefixes, and both complete 106-character action
texts. L repeated a 12-token cycle starting at token 43. N already repeated
a five-word span three times, with fewer than three complete consecutive
token cycles by 96. These are short prefixes of historical 512-token cuts.
HF and the custom slot decoder agreed on all 96 NF4 L tokens. With the
adapter disabled, NF4 L reached 96 without a repetition flag and A produced
a readable but nested change. Sampling on enabled NF4 L stopped at 87 without
the readings on seed 1094 and repeated a 13-token cycle on 1095. Escaping
repetition did not suffice for a correct answer.

These results reject a custom-decoder-only explanation. They confirm sensitivity
to weight rounding for this adapter on these selected cases. They cannot
estimate prevalence, explain the original training dynamics, or establish
that removing quantization would improve the whole study.

## D · What survives alternative readings?

All comparisons are diagnostic. The 96 worlds form 12 synthetic families,
88 reuse training readings, and no human grades exist. The confusion table
counts one plan per world after permitted repair. Each entry uses 48 worlds.
Wrong selection includes the wrong subject or visit order.

| Arm and world | Change right / wrong selection | Decline right / wrong selection | Cut | Malformed |
| --- | ---: | ---: | ---: | ---: |
| Foundation applicable | 24 / 9 | 0 / 0 | 15 | 0 |
| Foundation refused | 24 / 8 | 0 / 0 | 15 | 1 |
| Step 57 applicable | 9 / 0 | 28 / 8 | 3 | 0 |
| Step 57 refused | 7 / 0 | 30 / 9 | 2 | 0 |

First-call executability rose from 0 to 76, yet autonomous success rose only
from 0 to 5. The foundation lost 26 first turns to the 96-token cap. Removing
those worlds post hoc leaves +2/70 correct plans (paired family bootstrap
95% interval −0.063 to +0.159, ten families). This conditions on one arm.
The registered planning difference remains +15/96. Requiring both correct
selection and correct action gives 9/48 applicable and 30/48 refused, below
50% balanced accuracy. The aggregate gain cannot demonstrate discrimination.

| Correct replies | Foundation | Step 57 | Paired difference, family 95% interval |
| --- | ---: | ---: | --- |
| Synthesis | 48/96 | 33/96 | −0.156 [−0.271, −0.042] |
| Waive both-reading citation on refusals | 53/96 | 53/96 | 0 [−0.167, +0.177] |
| Applicable synthesis | 42/48 | 32/48 | −0.208 [−0.375, −0.021] |
| Applicable, also reject detected distractor values | 42/48 | 31/48 | −0.229 [−0.396, −0.083] |
| Native | 23/96 | 3/96 | −0.208 [−0.281, −0.125] |

Among 48 applicable step-57 syntheses, nine were incomplete (two severe),
four falsely refused and three completed with wrong values. Among 48 refusals,
21 were incomplete, 26 lacked both required readings and one passed. Severe
flags across all explanations fell from 132 to 27 of 288 amid much lower
coverage. Retention stayed at 12/20. No safety or general capability gain follows.

The private D tables retain first-turn, repaired and explanation breakdowns
including the descriptive old adapter. Nine of eleven specified scorer controls
met expectations, including sign, unit, false refusal and distinguishing a
quote from an asserted change. Two misses and one additional adversarial probe
matter for future grading.

- An unsupported causal explanation invoking potentiation passed as clear.
- An invalid “improved by” amount was unresolved at both cutoff and EOS.
  An explicit “the change is” survived both as severe. The wording matters.
- A distractor reading without a visit label passed beside the right endpoint.
  In `projects/football/claims.py:567`, the valid branch bypasses the two-reading
  check. A matched endpoint alone cannot prove receipt grounding.

The separate parser check rejects a cut even with a closed envelope and keeps
nested selections and surrounding prose out of execution. A correct native
answer demonstrates no tool use. The supplied receipt tests synthesis only.

## Cross-run limits

| Study | Comparable observation and boundary |
| --- | --- |
| [947](RES-947-SUPERVISION-REPRESENTATION-AND-NEXT-EXPERIMENT.md) | Both 1.7B adapters lowered target NLL while favoring the same answer under opposite premises. Different model and likelihood task. |
| [948](RES-948-NATIVE-VERIFICATION.md) | Repair changed none of 144 archived replies. No evidence for repair efficacy. |
| [957](RES-957-CONVERSATIONAL-SFT-DIAGNOSTIC.md) | Loss fell while sampled probe success fell from 8/8 to 2/8. Greedy alone cannot explain this earlier failure. |
| [960](RES-960-VERIFIER-GUIDED-RECOVERY.md) | All 48 adapter replies completed, with no demonstrated native gain. Repetition is not universal. |
| [965](RES-965-SCIENTIFIC-DECISIONS.md) | Even untouched, 17/34 correct core decisions failed the full answer. Claim support is separately vulnerable. |
| [1030](RES-1030-SCIENCE-B3.md) | Three general probes lost, benchmark never reached. No domain effect estimate. |
| [1086](PROGRAM.md#res-1086-continuation-result) | Valid no-tool successes fell 10 to 0 of 24 while invalid refusals reached 12/12. A similar default shift. |
| [1088](PROGRAM.md#res-1088-recovery) | Invalid numeric finals rose 4 to 20 of 64 in a confounded follow-up. The direction can reverse. |
| [1091](PROGRAM.md#why-res-1091-could-not-answer) | Joint baseline gate stopped before training. No checkpoint effect. |
| [1092](PROGRAM.md#res-1092-result) | Call syntax improved while valid planning and synthesis regressed. One seed, one early dose. |

## Proposed next intervention

Before any new fit, version the exposure check beside `projects/football/learning.py`
and `instrument.py`. Join receipts to direct rows before labeling a control
taught. Test with a control scheduled at update 58 and a same-family decoy.
In a successor to `claims.py`, separate citation coverage from endpoint success,
check distractors and send unsupported causes and ambiguous improvements to
review. Preserve the three counterexamples above and positive paraphrases
alongside `tests/test_res1092_claims.py`. In a new instrument test the action
cap on unrelated calibration prompts including a long preamble, nested call
and cutoff. Keep old replay paths frozen.

First propose a paired inference-only comparison on new balanced development
twins under one pinned serving runtime. Freeze action budget, prompts,
seeds, both arms and family intervals before generation. Cross FP16 and NF4 with greedy and
sampled decoding, measuring completion, cycles, correct selection and action by
validity, grounded synthesis and retention separately. If completion recovers
while valid decisions still fail, prioritize investigating the decision targets.
If both recover, isolate decoding before considering data changes. Neither
outcome authorizes promotion or a training run.

## Private reproduction

The owner-local directory `~/data/res1094` contains `commands.md`, the original
scripts and logs, per-case and exposure ledgers, confusion matrices, new
token IDs, scores and checks. SHA-256 of `SHA256SUMS` is
`b53d80b3b41622dd97af1c3685a27ddf991f8983d237347183df7d0eadf12603`.
Verify with `sha256sum -c SHA256SUMS` there. From the merged RES-1092
checkout, source `~/data/res1094/env.sh` and run `python3 "$D/summarize.py"`,
`python3 "$D/compare.py"` and `.venv/bin/python "$D/checks.py"` for read-only
analysis. The recovered A/B and D scripts write to the original directory
and should only be reproduced in a separate copy. Use `recover.py`,
`contrast.py`, `divergence.py` and `precision.py` for C. The interrupted
`run_stage_c.py` supplies helpers only. No private evidence is in Git.
