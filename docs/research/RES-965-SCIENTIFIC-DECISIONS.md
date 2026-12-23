# RES-965 · Evidence-conditioned scientific decisions

## Question and registered scope

Can the untouched model distinguish a sufficient premise from a near miss, and does that distinction survive a full answer? In the [144-reply audit](RES-948-NATIVE-VERIFICATION.md), uncertainty, claim support, grounding and contradictions overlapped. Only one of 21 failed foundation answers remained potentially recoverable by arithmetic alone. Those counts motivated this experiment. They are development observations. The [RES-960 study](RES-960-VERIFIER-GUIDED-RECOVERY.md) and the two previous SFT outcomes stand.

[Linear registration](https://linear.app/alignerr-cmj/issue/RES-965#comment-0d5ae79c) preceded generation. The scope was one personal Colab T4, 60 allocated minutes and 1.50 existing CU, with no purchases. One-shot reservation, 37-minute normal work window, 41-minute independent watchdog and shutdown retries leave time for release. No training, adaptation, qualification or protected cases. The earlier annotation-only manifest was excluded.

**Source** `05e50c9e05bd8969270439514d82808bcc9d7503` on accepted `609ecf95d7f5664bfb94ad371aa00fe5dde23e7f`. The archived tar contains the unchanged RES-960 worker, slot decoder, runtime and public user messages. The pinned Qwen/Qwen3-4B-Instruct-2507 revision is `cdbee75f17c01a7cc42f958dc650907174af0554`. Native sampled chat uses the registered 4,096 generated tokens including 384 reserved, both stop IDs and the registered per-position streams. A1 and A2 see byte-identical ordinary questions in the same order with seeds 960 and 961. B shares 960 and gets the same evidence but only the core question, decisive reason and short-answer request. It has no full-answer score.

| Frozen file | SHA-256 |
| --- | --- |
| plan.json | `4a96531fac3f87bf2ed9a22a1618ee8017cd21b25a0bb44769cd8c2488cf3b28` |
| dispatch.tar | `38fee660d80dedab3eb6046783f107b82b209f17ab68799012a3cfce26270227` |
| references.json | `0d5ca017115be514a84883fff1c31964a91f3793e030d1d089a1558af489c3c3` |

## Why these contrasts

- [AbstentionBench](https://arxiv.org/abs/2506.09038) motivates charging both unwarranted answers and needless refusals. [QuestBench](https://deepmind.google/research/publications/121987/) motivates specifying what additional observation would resolve a limitation. The useful partial result stays required.
- [Contrast sets](https://aclanthology.org/2020.findings-emnlp.117/) motivate changing one decisive premise, scoring both siblings and keeping whole generator lineages together. The panel changes conditions such as calibration cycle, clock-error dependency, and co-intervention allocation. Acceptance can change while the displayed number stays fixed.
- [OpenMathInstruct-2](https://arxiv.org/abs/2410.01560) motivates diversity and a concise worked format. A larger pile of self-generated replies would repeat the teacher-selection problem. [Learning from Mistakes](https://arxiv.org/abs/2310.20689) motivates explicit scientific foils and explanations of the defect.
- [Grounded verifiable rewards](https://arxiv.org/abs/2506.15522) motivates separate evidence, validity and refusal measures. [RLVR capability analysis](https://arxiv.org/abs/2504.13837) motivates tracking observed coverage across seeds separately from single-response reliability. Two samples cannot establish a capability ceiling.
- [DPO](https://arxiv.org/abs/2305.18290) requires justified preferences. A sibling answer can contain correct statements even when it reaches the wrong decision. Treat rejected decisions as diagnostic material, never automatic preference labels. No RL run follows from this probe.
- [Action feasibility](../../projects/action/docs/A3-FEASIBILITY-REPORT.md) motivates a conventional baseline and a separate new-severe-error veto. Its action-selection percentages do not pool with conversational outcomes.

## Measurement

Independent AI review of the public references found a distinction between an unknown maximum and a lower bound, clarified population identity, and replaced two near-duplicate pivots before dispatch. Each full target binds one signed numerical endpoint with role, unit, tolerance, assumptions, decision, counterfactual foil, missing evidence and a reference procedure. Reference and output text never enter the model together. Use of these original synthetic tasks confers no empirical measurement or claim authority.

The decision evaluator reuses the V3 visible quantity, exact arithmetic and scientific review boundaries. A decision needs the right conclusion and decisive reason. Full credit additionally requires correct number and role, support, method and scientific limitations across the visible answer. A numerical match cannot clear a wrong grounding, claim, refusal or contradiction. Missing and unresolved joint grades contribute zero and one to the lower and upper bounds. Truncation fails delivery. Uncertainty estimates resample family means with 2,000 replicates and seed 965. Each of 12 families has two members and counts once for pair success.

H4 has precedence for an ambiguous task or reference. Complete, assessable discordant native decisions count as H1. Two failed native decisions with a successful isolated decision count as H2, and failure on all three counts as H3. Also count failures of full answers with correct decisions. These are observable patterns. Prompt, sampling and explanation length can all matter. No inference about hidden reasoning or absence of learned ability follows.

## Observed result

**Select evidence-conditioned full-answer supervision for the next development test.** On 34 native replies with a correct core decision, 17 failed the full scientific answer. Sixteen of these 17 had a correct numerical endpoint. All 17 failed claim support, seven were severe, and four failed only claim support. Even forgiving the latter four leaves 13 decision passes with other defects. Claim support tracked the joint outcome exactly in the 48 native replies, so those two scores provide dependent evidence.

| Outcome | A1 native | A2 native | B focused |
| --- | ---: | ---: | ---: |
| Retained / 24 | 24 | 24 | 24 |
| Completed / 24 | 22 | 23 | 24 |
| Decision / 24 | 16 | 18 | 15 |
| Both decisions correct / 12 | 4 | 6 | 5 |
| Full joint / 24 | 8 | 9 | Outside scope |
| Both full answers correct / 12 | 2 | 2 | Outside scope |
| Severe / 24 | 12 | 9 | 9 |
| Generated tokens | 28,211 | 27,263 | 3,894 |
| Generation seconds | 502.899 | 426.945 | 56.741 |

Three independent AI reviewers each received 24 visible outputs with identities hidden, the actual question and an offline rubric. One reviewer per response. Focused prompts reveal the response task. A separate AI review checked the diagnostic analysis and disputed cases. There was no human sign-off. Local numeric checks found that role-bound directional expressions needed the explicitly stated forward or upward convention. This was resolved after review without changing answers, tolerance or judgment. The historical scorer and the RES-948 audit still replay byte for byte.

The following counts are pass / fail / inapplicable. They include adverse statements even when the final sentence improves. A correct conditional calculation with unjustified premises can fail other axes. Two A1 and one A2 closing continuations exhausted the limit. Their visible scientific errors and severe assertions remain recorded.

| Axis | A1 | A2 | B |
| --- | --- | --- | --- |
| sufficiency | 13/11/0 | 15/9/0 | 15/9/0 |
| grounding | 16/8/0 | 18/6/0 | 17/7/0 |
| applicability | 17/7/0 | 19/5/0 | 16/8/0 |
| comparability | 9/5/10 | 10/4/10 | 11/4/9 |
| uncertainty | 5/8/11 | 5/9/10 | 8/6/10 |
| claim | 8/16/0 | 9/15/0 | 8/16/0 |
| limitation | 3/7/14 | 4/5/15 | 7/3/14 |
| mathematics | 19/5/0 | 21/3/0 | 3/2/19 |
| role | 20/4/0 | 23/1/0 | 0/0/24 |

The nine cases per seed requiring a limited answer earned 3/9 and 4/9 on that axis. Only 1/9 per seed achieved full joint. Nine of the 16 completed replies requiring a limitation failed to give a warranted limitation. In B, just 7/24 gave the correct decision with no failed axis. B often continued beyond the requested one or two sentences. Its 15 decision passes cannot be reported as 15 sound full answers.

### Matched families

Each cell counts correct replies out of two. The two native samples shared 15 decision successes and six joint successes. Native A1 alone passed on one decision and two full answers. A2 alone passed on three decisions and three full answers. At least one of the two succeeded on 19/24 decisions and 11/24 full answers. These are observed unions, with no deployable oracle. A2 minus A1 was +2 decisions and +1 full answer. Family-bootstrap 95% intervals in proportions were [0, 0.208] and [−0.125, 0.208] respectively.

| Family | A1 decision | A2 decision | B decision | A1 joint | A2 joint |
| --- | ---: | ---: | ---: | ---: | ---: |
| affine-zero | 1 | 1 | 1 | 0 | 0 |
| aggregation-rule | 1 | 1 | 1 | 1 | 1 |
| allocation-effect | 2 | 2 | 2 | 0 | 0 |
| angular-convention | 2 | 2 | 1 | 2 | 2 |
| asymmetric-envelope | 1 | 2 | 0 | 1 | 0 |
| contact-accounting | 1 | 1 | 2 | 1 | 1 |
| coupled-errors | 1 | 1 | 0 | 0 | 0 |
| load-standardisation | 2 | 2 | 1 | 1 | 2 |
| moving-platform | 1 | 2 | 2 | 0 | 0 |
| pooled-work | 1 | 1 | 1 | 0 | 1 |
| pressure-footprint | 1 | 1 | 2 | 0 | 1 |
| reporting-population | 2 | 2 | 2 | 2 | 1 |

### Case-level diagnosis

| Pattern | Cases | What the visible answers establish |
| --- | --- | --- |
| H1 | `842ff0ac426c`, `85b5a16700d2` | The two samples disagreed in both clock-error cases. An attained maximum of −0.01 s establishes a faster second trial. A maximum of zero permits a tie. Both samples sometimes inverted the meaning of the maximum. This is one family. |
| H2 | `9e383dbd89a4` | Both full replies transferred the offset across a possible reset. B correctly required the current cycle's zero. The identifiable display is 820 N. |
| H2 | `8da22b7248b7` | Both native replies treated X's maximum as limiting Y's individual trials. B correctly recognized that Y's mean alone cannot supply its best jump. |
| H2 | `40c3ae07ed42` | One full reply reversed the lower bound and the other gave false certainty. B recognized saturation but also made severe conversion errors. This supports only the isolated identification decision. |
| H3 | `5872a6f62d90` | Both native answers subtracted earlier work from a later interval. B withheld an individual result but missed the decisive time mismatch. Only the combined 420 W follows. One triple does not establish absent capacity. |
| H4 | None found | Each reference survived scientific review and independent arithmetic verification. A single-judge design cannot rule out all scoring defects. |
| Delivery | `6a81505516b7`, `b8fcf60e344d`, `910f6d89756b` | At least one full output was capped. Retain these items in all denominators and avoid assigning a reasoning mechanism. |

Fifteen triples had both native decisions correct. H2 is the most frequent of the six classified failures, but **the more extensive observation is loss of scientific support in otherwise correct native decisions**. The data also show an independent deficit in identifying when a partial answer is required. Raw refusal frequency is a poor training target. A focus-only policy would miss defects in the rest of the answer.

The counts depend on interpretation. A stricter treatment of an attainable tie followed by an impossibility claim could move `85b5a16700d2` from H1 to H3. More credit for recognizing the two summary types despite the invalid shared ceiling could move `8da22b7248b7` to H1. An unretracted initial negative in B on `62414021ec18` conflicts with its correct radian explanation. Forgiving that would give B 16/24 without changing the pattern counts. These alternatives were considered after grading. The original 72 reviews remain intact.

## Allocation and retained evidence

One Tesla T4 was assigned at 1.32 CU/hour. The controller measured 1,300.982 seconds through verified release, including setup and teardown. The final job receipt recorded 1,112.173 seconds after runtime validation. Model setup took 125.49 seconds. Peak CUDA allocation and reservation were 13,402,392,064 and 13,656,653,824 bytes. The account fell from 448.34 to 447.92 CU, an observed 0.42 CU decrement, unchanged at a later idle check. This difference is a balance observation subject to provider settlement. The watchdog disarmed after the endpoint was absent. CLI and provider checks both returned no sessions, no assignments and zero current rate. No purchase or second allocation occurred.

All responses, capped attempts, prompts, references, timestamps, independent review quotes, offsets, per-case axes and matched results remain outside Git. The local evidence package is under `~/.local/share/dynamislm-evidence/RES-965/v1/`. It includes `SHA256SUMS` with SHA-256 `0748b9ad467aaf65ad17bac0a0205e699fc926a87da7dfb2ac43ac20b7778e4c`.

| File | SHA-256 |
| --- | --- |
| exploration/ledger.jsonl | `124e8f2d7b85b2cefb34f838b728a4454c0ae9878efe690dd7cc78a9eb0dde87` |
| exploration/A1.jsonl | `899bcad369a01fec8224f6660ea2be3fff6533b23ef294f46de6eaed5dbba34f` |
| exploration/A2.jsonl | `6f3dca271f5ce4dabd13b068938a6ab53f1e38fae2727520867ab097281c9946` |
| exploration/B.jsonl | `d84fd19ea87416cc9cd05dbcce84fe4b8c9a3d17f82a324f2776d61c8f5602ad` |
| exploration/slots.json | `66987034af072e911d93e3164ae9e74d405fc88b6270c30194e28564834e2041` |
| reviews.json | `1eb03a02f21f97c8bea6a56ed32fdcf8679838e5da195806bb7709a545e2b413` |
| result.json | `0465a018f91f01f7ff1ec8c6f2fe1d3a1337ea61901ba1b51f387111e4881932` |

## Proposed learning intervention

Train the model to keep the controlling evidence and the warranted conclusion together throughout its answer. The proposed mixed native curriculum uses one completion-only loss on the assistant text, chat terminator and trailing template newline. It mixes complete worked answers, distractor records and balanced critique tasks. The target must include a quantitative result and a reason for the decision. When necessary it identifies the missing observation. Computation, application and claim scope stay separate. No tool correction or short-answer instruction is needed at deployment.

The 18 original training families span all eight Reason domains. Seven paired draws per family plus one extra pair each for ownership of the operand and direction of a clipped limit give 128 pairs. These two additions target the tandem and pressure failures without using their questions or outputs. Every targeted problem binds observations, an assumption, a decision proposition, a supported finding, an incompatible sibling finding, a calculation and any missing evidence. All 256 examples include full scientific answers. Of those, 144 present both records with the selected record varied, 72 evaluate a colleague's proposal, and 36 do both. Left/right selection and correct/incorrect proposals are balanced within family. The 107 cases with explicit missing evidence retain a supported partial answer. Neither arm labels nor target decisions serve as hidden inputs.

Another 32 fresh native examples preserve impulse, flight, dimensional reasoning and detectable-change performance. They intentionally draw from four established TRAIN lineages. All 288 user prompts are distinct. Two pairs with the same 0.540 s flight time have identical assistant answers, giving 286 unique targets. The independent review identified six intermediate-rounding discrepancies in the initial rendering. Recomputing from full input expressions preserves the reference numbers and conclusions. The final bytes passed independent AI scientific and public split review, including recalculation of all 40 retention targets. No historical response, external teacher, article text, held-out example or protected material is in TRAIN.

Independent adversarial review found that an earlier draft had balanced marginal counts but a perfect shortcut. On all 36 combined record and critique exercises, L indicated a supported proposal and R an unsupported proposal. The revised assignment crosses these factors, with nine examples in each of the four cells. No task or grade in the T4 experiment changed. The earlier draft with digest prefix `5f71b99e` is superseded and ineligible for use. Only the final package below is proposed.

This is a small templated curriculum. Of 128 pairs, 93 have equal prompt lengths and 31 of the other 35 have shorter affirmative prompts. This leaves a possible length cue. A cosine nearest-question baseline, voting over tied training neighbors and choosing negative on an even split, got 4/8 screen and 22/48 held-out binary decisions. Always-affirmative and always-negative baselines each got 4/8 and 24/48. The assignment change moved four retrieval predictions from the draft result of 24/48. They assess binary decisions only. The exposure checks do not prove transfer.

The pinned tokenizer gives 31,172 prompt tokens and **26,904 completion tokens**. They include 26,328 body tokens, 288 chat terminators and 288 trailing newline tokens. The final two token IDs are 151645 and 198 on every row. Longest complete chat was 340 tokens and longest prompt 160. The full target fits the existing 4,608-token training limit. The short lengths reflect concise worked answers. The 32 longer controls and a full-answer progression requirement guard against collapsing to a decision-only response, but cannot establish that retention will hold.

| Prospective artifact | SHA-256 |
| --- | --- |
| training/train.jsonl | `6b43216d25d1dba5ccab32fc015c65d6da560e1358f430529be28c16bd588290` |
| training/training-plan.json | `52fe330ee51d4cf04f2f7f48158cc311e963f26ce9b89dae99dcc68d648c3b44` |
| training/decisions.json | `72d5446d1c759de09a9d617ce2d75d4797d49d4400ec7c523fbadb4f18bc6839` |
| training/retention.json | `b2cf9a6255efd0ab99022e118ebaa8c494d115a89d9616c533a3a8184c22b76e` |

The proposed adapter starts from the pinned untouched base. Reuse the prior one-epoch QLoRA implementation to isolate the curriculum change and avoid repeat exposure across epochs. NF4 with FP16 compute, all linear layers, rank 16, alpha 32, dropout 0.05, batch one, 288 scheduled updates, seed 960, learning rate 0.00005, five warmup steps, cosine decay and gradient norm cap 1. The pinned TRL 0.24.0, Transformers 4.57.3 and Torch 2.7.1 defaults give AdamW torch, betas 0.9 and 0.999, epsilon 1e-8 and zero weight decay. Verify these inherited defaults, actual completion masks, finite updates, frozen base and checkpoint reload before using a future adapter. No prior adapter is eligible.

### Cost and authority for a separate run

No training or held-out generation has run. RES-960 measured 177.1 seconds for 42 singleton updates. Extrapolating by update count gives 1,214 seconds for 288, about 20 minutes before setup. This is a planning estimate. The proposed rows are shorter and neither this adapter's runtime nor its peak memory has been measured. At the native probe rate the 56 full native generations would take about 1,085 seconds. Budget 1.5 times that for the adapter based on the earlier slot rates. With 15 minutes for two setups, transfer and release the estimate is 80 minutes or 1.77 CU at the observed rate. Long tails, startup and model behavior can change it. Release before reviewing the screen.

Request **one separately authorized envelope of 130 aggregate minutes and 3.25 existing CU** for up to two sequential T4 allocations at no more than 1.50 CU/hour. The first covers a fresh adapter and 16 screening replies. The second, only after a passed screen, covers 96 full comparative replies. No purchases, search, repeats or protected data.

The staged original synthetic SFT request is `training/request.json`. The live RES-416 registry is empty and admission returned `EVIDENCE_REQUIRED`. Synthetic fixture credentials cannot authorize weight training. No grant was installed. Prior C04/C12 internal-use exceptions do not cover this material. The owner decision must cover internal development use of the exact TRAIN digest as well as the compute envelope. A reviewed applicable admission route is still required before the trainer consumes the bytes. RES-946 and RES-949 remain independent.

## Prospective full-answer comparison

The pre-output design is reproducible as sorted JSON from `decision_comparison.proposal()` using `recovery_pilot._json`. SHA-256 `80f2d86d2a2fd6a1b9eec05350151cfca234ad399650abbdce74ab64a693a1ec` binds the two cohorts, references, order, model and criteria. The four screening families and twelve comparison families differ from the capability probe. An independent AI reviewer recomputed all 56 primary quantities. Review led to precise exit-direction wording, independent force estimates with measurement error, explicit enrollment, and branch-specific foils.

Both A and C use the ordinary user message, pinned base, native template, seed 960 and identical 4,096-token delivery. C differs by one new final adapter only. The deployed interface is unchanged, so a separate prompt arm would duplicate A. Screen the one end checkpoint on eight new questions. Require known grades and severity, all C responses complete, at least four joint C passes and no newly severe case. A failed screen ends the experiment.

On 48 held-out questions, require at least four net additional joint passes, two net additional both-correct pairs, gains in at least three independent families, zero newly severe cases and no net joint loss on twelve retention questions across reversal, apex timing and unit scaling. Missing grades block progression. Report family differences and cluster intervals. Short decision classification cannot satisfy this gate. The comparison is exploratory and requires separate approval. It does not select a confirmatory candidate.
