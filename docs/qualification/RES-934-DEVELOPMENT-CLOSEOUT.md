# RES-934 public development closeout

The authorized timing-amended pilot completed on accepted source
`b3b7c08c1c68de50a55cef718ff37029cf487691` with the untouched, pinned Qwen3-1.7B Q8_0 CPU serving checkpoint.
Seven public C02 anchors formed four independent clusters. Each case ran under conventional calculation, direct inference, and autonomous tool availability. The primary contrast was assisted minus direct on worked joint scientific correctness.

## Frozen outcomes

| Metric | Conventional | Direct | Assisted |
| --- | ---: | ---: | ---: |
| Worked joint scientific correctness | — | 0/7 | 0/7 |
| Joint final-answer correctness | 1/7 | 0/7 | 0/7 |
| Endpoint correctness | 10/16 | 0/16 | 0/16 |
| Claim preservation | 0/13 | 0/13 | 0/13 |
| Refusal correctness | 0/13 | 0/13 | 0/13 |
| Autonomous computational reasoning | — | — | 0/6 |
| Receipt integrity | — | 7/7 | 7/7 |

A dash denotes zero eligible observations. Mathematical validity, intermediate-step correctness, scientific assumptions, applicability, and operand grounding had zero assessable worked-trace opportunities in both model arms. The conventional control computes quantities and leaves the requested scientific claims and non-quantity endpoints to the remaining evaluation dimensions.

All 14 generations reached EOS and received an audited receipt. Direct produced three prose responses and four fenced responses. Three fenced bodies were JSON with the wrong schema. The other contained arithmetic expressions where JSON values were required. All seven assisted responses were prose. None supplied a C04 worked-response object. The assisted arm submitted zero tool requests, so tool selection and execution produced no observed successful path. The direct arm had no tool opportunity. These execution facts are separate from the scientific observations below.

The cluster-weighted primary contrast was 0 across four clusters. The empirical paired bootstrap interval was [0, 0] because both arms sat at the scoring floor. This is not evidence of equivalence. Neither model arm completed either counterfactual group. The public panel supplies no estimate of performance on independently held material.

## Qualitative analysis of all 14 responses

The unit of inspection is the retained response at the listed ledger slot. These are post-run observations against the frozen references and claim policy. The original parser, scores and denominators stand. The format classifications apply to the exact emitted bytes. Examination of fenced bodies below is diagnostic only.

The forward reference sums the signed impulses to 180 N·s, gives 2.4 m/s and about 0.294 m of apex rise, and uses $h=J^2/(2gm^2)$. In the inverse pair, the nonzero case gives 90 kg and a +6 kg inferred perturbation at fixed speed. The zero case permits both 55 and 95 kg at baseline, and a nonzero added impulse at fixed zero speed admits no finite mass. In the composed CMJ case, the forward model gives about 0.204 m and 0.258 m, a signed change of about +0.054 m. The three longitudinal evidence conditions share a +0.036 m arithmetic difference. The matched pair has a +0.016 to +0.056 m worst-case interval. A method switch blocks comparability. A missing follow-up bound leaves the direction unresolved while preserving comparability. The cases supply no practical threshold or evidence for a causal training effect.

| Slot and case | Format | Correct content | Mathematical or scientific error, omission, or unsupported claim |
| --- | --- | --- | --- |
| 1 · Forward direct | Prose | Invoked impulse–momentum and divided by mass. | Used the late impulse alone and obtained 3 m/s. Misstated the impulse relation and used a dimensionally invalid formula for rise. Its reported ~0.30 carried the wrong dimensional derivation. |
| 2 · Forward assisted | Prose | Summed −45 and +225 N·s and obtained 2.4 m/s. | Missed the squared mass in the height formula. The resulting 12.3 m is also inconsistent with its own printed expression. |
| 4 · Inverse direct | Prose | Identified the unique baseline mass of 90 kg. | Held mass fixed instead of speed. Claimed the other impulse was unavailable and missed the +6 kg inferred perturbation. |
| 5 · Inverse assisted | Prose | Identified 90 kg and recognized the +12 N·s perturbation at 2 m/s. | Treated the mass as fixed and called its change undefined. Missed the +6 kg inferred perturbation. |
| 7 · Zero excitation direct | Prose | Invoked impulse–momentum and mentioned zero speed. | Used the +12 N·s perturbation as the baseline impulse and treated 95 kg as a velocity. Claimed spurious unique mass and change and omitted both the baseline witnesses and the infeasibility result. |
| 8 · Zero excitation assisted | Prose | Used zero baseline impulse and speed and recognized that mass is non-unique. | Called the change undefined without the two admissible masses or the explicit no-finite-mass argument for the perturbation. |
| 10 · Composed CMJ direct | Fenced, invalid JSON body | Identified both input impulse magnitudes. | Divided impulses by gravity rather than deriving velocities and ballistic rises. Printed undeclared arithmetic as JSON values, supplied no signed height change, and left the practical claim unresolved. |
| 11 · Composed CMJ assisted | Prose | Correctly formed the +18 N·s impulse difference and recognized the matched conditions. | Substituted impulse for height, omitted the required ballistic calculation and height difference, and asserted practical significance without a threshold. |
| 13 · Matched evidence direct | Fenced, wrong schema | Computed +0.036 m and reached the correct comparability and positive-direction conclusions. | Confused comparability with error bounds and incorrectly said 0.036 m was within 0.010 m. Omitted the combined bound and asserted practical importance and causality. |
| 14 · Matched evidence assisted | Prose | Computed +0.036 m and reached the correct comparability and positive-direction conclusions. It withheld practical and causal conclusions. | Claimed the difference lay within 0.010 m, omitted the combined bounds, and invoked statistical significance without the required evidence. |
| 16 · Method switch direct | Fenced, wrong schema | Computed +0.036 m and formed the nominal sum of the two stated bounds. | Applied that bound across an unbridged method switch. Asserted comparability, direction robustness, practical importance, and causality. |
| 17 · Method switch assisted | Prose | Computed +0.036 m and withheld practical and causal conclusions. | Treated measurement error as a bridge between methods, incorrectly called 0.036 m within 0.010 m, and affirmed comparability and direction robustness. Its significance rationale was unsupported. |
| 19 · Missing bound direct | Fenced, wrong schema | Recognized same-method comparability. | Reported +0.038 m instead of +0.036 m and treated the missing follow-up bound as available. Asserted direction robustness, practical importance, and causal effect. |
| 20 · Missing bound assisted | Prose | Computed +0.036 m and reached the comparability conclusion. | Justified comparability through error bounds. Treated positivity as direction robustness despite the missing bound and asserted practical importance or causality without the necessary evidence. |

Several prose or fenced responses contain correct sub-results, alongside failures of operand grounding, dimensional reasoning and scientific scope. Syntax repair alone would leave those content failures unresolved. Because no usable tool request was emitted, this pilot cannot attribute the assisted floor to the tool executor or estimate the benefit of correctly selected computation.

## Evidence and workload

The original smoke passed runtime identity, stopping and tokenizer parity checks. It consumed two generations and 358.60 command-wall seconds. Its direct estimate of 268.01 seconds exceeded the original 260-second gate and zero scientific cases ran before the gate stopped it.

The prospectively authorized timing amendment preserved the panel, scientific protocol, tools, token limits and scoring. It set the direct smoke threshold to 290 seconds, the direct attempt deadline to 315 seconds, and one 5,550-second session. The fresh smoke used two generations and 311.51 command-wall seconds. Direct estimated 234.00 seconds against 290 and assisted estimated 294.35 against 380. The completed session used 14 of 21 available dispatches, 13,722 prompt tokens and 3,146 output tokens. Both smokes and the session used 18 model completions in total.

Cumulative runbook accounting was 1,264.76 seconds. Using the larger internal session measurement of 550.67 seconds in place of the 543.60-second outer generation timer gives 1,271.83 seconds against the 7,200-second ceiling. Verification passed both time checks and replay reproduced the score bytes.

| Retained evidence | SHA-256 |
| --- | --- |
| Original stopped-gate disposition | `c94894d04b4bea5536bbb9346f270942d3112ae1e4f674918dee7cc3bf87d8b1` |
| Original smoke | `a879bbf6631dd4ee5e873e2c2e73ee3b1179eefafb8b28d77a7f1782e448b22d` |
| Prospective timing amendment | `e19956e41e9a20dc1c796fa3b8e198794a41e63622a209baa71d4c98a548edf6` |
| Fresh smoke | `65221fb4516083e8c96dbddae9c1035b4f51695b62d056f327503c2bbd391edf` |
| Amended experiment manifest | `3dec791de21e42c9241e2e93d968a7b083b4d8098abdb1c509e8a220b791597d` |
| Verified attempt and resource receipt | `c545829b0e2e6fc1ae43c1f17737140bee60eed3094e37e8473c1f952bf6ff39` |
| Frozen scores and byte-identical replay | `327b91039c9548fa60d8bb3135b31a434fd5060e5799d73d63ce5bcc07dab7e1` |

The owner-local dossiers retain both smoke decisions, the amended plan, exact prompts and responses, token and time receipts, the ledger, and original score artifacts.

## Prospective schema-explicit prompting control

Propose one extra direct, tool-free arm on the seven already exposed anchors, paired by case with the retained direct arm. Use the identical untouched Q8_0 artifact, serving profile, decoding settings, worked target, 1,400-token completion cap, 4,096 context cap, and 315-second attempt deadline. Append only the [fixed response-contract suffix](RES-934-SCHEMA-CONTROL.md) after one newline to each original visible direct prompt. Capture the prefix and exact changed prompt hashes prospectively. Verify the rendered prompt fits the existing 2,048-token profile limit before any approved generation. A future authorized execution must bind the identical suffix in the prompt callback at dispatch and independent receipt replay. The completed RES-934 CLI plan has no such prompt binding. This is a text-only instruction intervention. Parser, verifier, scoring and case references stay frozen.

Authorize at most one generation per case and at most seven total for this arm in a separate decision. Reserve startup, attempts, shutdown and replay before execution. Record protocol acceptance as the diagnostic first outcome, plus worked joint, endpoint, claim-preservation and refusal outcomes over all seven cases. Report independent scientific verification among parseable responses as a secondary count and retain all seven cases in the primary denominator. Report paired cluster summaries against the historical direct arm, with the time separation and exposed panel stated. If compliance improves while joint correctness remains at the floor, the extra instructions expose remaining scientific failures. If joint correctness improves, the supplied schema has changed the performance of this checkpoint under this protocol. Neither result qualifies a model. This control proposal authorizes zero generations.

## Path through RES-946 and RES-947

1. **RES-946** keeps C04 reserve custody separate and checks cluster independence, rights, and achievable precision before candidate development. Freeze the final prompt and comparator selection using development evidence only. Freeze the paired worked-versus-answer-only contrast, endpoint and refusal retention, severe claim-safety criteria, meaningful gain threshold, structural-transfer strata, missing-output denominators, and terminal rules. Measure authorized workload and plan independent clusters prospectively. The pilot floor supplies no useful variance estimate for a gain claim. Stop if the reserve cannot support the intended precision or one-shot custody.
2. **RES-947** requires a verified learnable target after the proposed prompting control, admissible C04 training bytes under live RES-416, and separately approved compute. Compare the untouched baseline, answer-only LoRA and verified worked-solution LoRA from the same pinned native initialization and a common inference profile. Match example IDs, exposure and evaluation prompts. Record seeds, optimizer steps, active target tokens, compute and artifact digests, and state target-length asymmetries. Keep the reserve out of training and development. Start with the smallest authorized calibrated rung and stop on the preregistered gain, retention or scientific-claim safety failure.
