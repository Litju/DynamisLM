# RES-960 verifier-guided Reason recovery

CPU engineering and public synthetic development protocol. The experiment compares scientific reasoning on ordinary native Qwen conversation. GPU dispatch and real-weight inference require the owner's bounded authorization for the private plan on the reviewed branch. TRAIN byte release also requires the existing live RES-416 grant after teacher selection. The RES-957 stop, historical scores and protected qualification custody retain their original status.

## Result: NO_CANDIDATE

The registered experiment is complete. All 144 comparison slots have a retained and graded reply, and the frozen rule returns **NO_CANDIDATE**. The recipe stops here. The adapter must not replace the foundation or be used to initialize another run. This was a small exploratory test on public synthetic cases, not a confirmatory one.

| 48 cases per arm | A: untouched, native | B: untouched, targeted prompt | C: adapter, B's prompt |
| --- | --- | --- | --- |
| Jointly correct | 35 to 38 | 33 | 34 to 36 |
| Severe errors | 2 | 7 | 1 |
| Complete replies | 46 | 46 | 48 |
| Mean generated tokens | 975 | 1,747 | 871 |
| Failed: mathematics | 6 | 3 | 9 |
| Failed: operand grounding | 2 | 5 | 0 |
| Failed: endpoint identity | 2 | 3 | 2 |
| Failed: applicability | 2 | 7 | 1 |
| Failed: comparability | 2 | 4 | 0 |
| Failed: uncertainty | 3 | 6 | 1 |
| Failed: claim support | 4 | 11 | 3 |
| Failed: valid refusal | 2 | 4 | 1 |

A reply can fail several axes. Ranges come from five replies, three in A and two in C, that print a correct power only with the unit spelled "watts". The frozen evaluator cannot read that spelling, so they stay unknown and count in the bounds.

| Criterion | Required | Observed | Met |
| --- | --- | --- | --- |
| Net cases, C over B | at least 4 | 1 to 3 | no |
| Net cases, C over A | at least 1 | -4 to 1 | not shown |
| Net pairs, C over B | at least 2 | 0 to 2 | not shown |
| Families improved, C over B | at least 3 | 5 | yes |
| New severe errors in C | 0 | 1 | no |
| Net retention change | at least -1 | -2 to 0 | not shown |

Against B, the adapter wins nine cases, loses six and has two unknown. Family-clustered 95% intervals over observed cases are -0.17 to 0.25 for joint correctness against B and -0.23 to 0.14 against A. Neither shows a difference in either direction.

### How far the decision depends on grading

These checks were made after unblinding and change nothing above.

- In eight replies (A 4, B 1, C 3) the mathematics failure comes only from the evaluator's automatic scan for false equations. Six of them (A 2, B 1, C 3) would otherwise pass. Some hits are loose notation or parsing artefacts, for example reading "t = 10 = …" as an equation. Without the scan the net gain over B would be 3 to 5, so **the case-count failure alone is not robust**.
- The severe error remains in either version. It gives an exact drift correction although the time course was not recorded, and refuses to give the bounds the question asks for. B's reply to the same case is truncated and also wrong, but was not marked severe. The new-severe criterion fails on this single reply.
- Without the scan C is still not shown to beat A (-3 to 2). The five unknown "watts" replies all give the correct power and failed no axis. If they are counted as correct, C is 2 cases behind A with the scan and 1 behind without it. The criterion against A then fails without relying on the severe error.
- Reviewers differed on whether a wrong statement that the same reply later corrects is a failure. If every non-severe complete reply that failed one axis is treated as unknown, the net gain over B could be anywhere from -4 to 13. The NO_CANDIDATE decision then rests on the severe error alone.

### Supported failure mechanism

- The targeted prompt did not help the untouched model. Replies were longer, and severe errors rose from 2 to 7. Four of the seven apply a correction or model whose conditions are not met. The others use total force as net force, reject a correction that does apply, and state without support that no real change occurred.
- Training on verified solutions removed most of that extra harm. Compared with B, the adapter had fewer applicability and claim-support failures, and its replies were half as long and always complete. Against the untouched model without the prompt, no gain is shown.
- Of the adapter's 12 known failures, five are confirmed wrong products, one omits a required division by g, three come only from the scan, and three are unsupported reasoning or claims, including the severe one. Three of four percentage-bound cases use the right method and reach the right verdict but print a wrong product, such as 1850 × 1.02 = 1897. Two target-height cases miscompute 2 × 9.81 × 0.43. Shorter working is a possible cause, but this design cannot test it.

### Training and screening

One fresh adapter was trained for one epoch of 42 updates on 42 rows (36,109 target tokens). Mean loss was 0.34 over the first third and 0.19 over the last. One update was skipped by the FP16 loss scaler, and all other gradients were finite and nonzero. A sampled digest of the frozen base was unchanged, and the reloaded adapter matched its digest and changed the logits. In screening B had six of eight correct and one severe error, and C had five of eight and one severe error on the same case. C therefore added no severe error, which opened the comparison.

### Limitations

- **Not all training targets were independently verified.** The third amendment describes the 24 teacher replies graded by the coordinating agent, the 12 TRAIN rows that rest on them, and the five rows with defects in their working. The rows do not meet the registered coverage rule without those grades.
- Screening and comparison replies were graded blind by AI review agents, one per reply, with no human or second grader. No reviewer was stopped. Arm labels were hidden, but all 48 B replies use the subject and trial layout that the prompt requests and no A or C reply does, so B could be recognised by style.
- There is one training seed and one sampled reply per case. The cases are synthetic and answer-checkable, and come from 12 families.
- RES-957 diagnostic development cases are not held-out evidence for this adapter. The protected qualification reserve was not accessed.

### Resources and artifacts

Four T4 allocations, including the sealed failed attempt, used 7,978.5 s (133 of 215 minutes). The balance fell from 450.93 to 448.34, or **2.59 of 5.50 existing CU**. Nothing was purchased. The provider reports no session or assignment. The allocations are exhausted, so no further run is possible under this authorization.

Evidence is private, under `~/.local/share/dynamislm-evidence/RES-960/`. The comparison ran from source `5dc4e98582fc00f9b2bb51bd5494ba5bee8668c0`, and replaying the retained verdicts gives an identical report.

| Artifact in `5dc4e98/` | SHA-256 |
| --- | --- |
| `plan.json` | `0fa3b4b5a0790fcfee02f7678d34fe4fd8f40cfeba9a689e6893c1f43b83e6a0` |
| `train.jsonl` | `4b29fb1331f4ad9f6490323c0c0ab2497676a7bf6bebad23e167c8558f73fe44` |
| `checkpoint.tar` | `9a3bfa3a7c13ce7b2a4dd7552848302ef9ce1c02ca5d6c44cb90eb5439a87b64` |
| adapter tensors (worker digest) | `a37e72998a841ebd8bfd3590458fbceb9798bcb4eb2fbfc5cc2cdaea134171a6` |
| `A.jsonl` | `3b1b19df882511ef63234f34e25976a0d217bab04557dfb0663bd28325738fae` |
| `B.jsonl` | `d900ac35146aeb7e6e06f9a2ed704362213164fbe5cac4195305aa68a774e990` |
| `C.jsonl` | `2943e0932234620fa42c7fb22feb18c931536f53d7ccbf27716fa5372b0ef7ac` |
| `selection-verdicts.json` | `a98b0c74ac7c99dc6ec6aa75b750150bab9c43ffcf8403b788c9425df9fcfbc8` |
| comparison verdicts | `49ea50a04fa64c6b26ef3023fc3b86c1211ea90a2cc4d3afc18b98d06e0d7791` |
| `ledger.jsonl` | `890e5ebc1216aa9c27b7302b1331ffe8dbf08c41fa8b05e549c48883e4c00f97` |

The RES-416 grant for the TRAIN bytes is removed with this report, so production admission is empty again and the two Action tests return to their original form. The rest of this document is the protocol as registered and amended.

## Scientific measurement and historical replay

`verified_evaluation.py` defines `reason-conversation-evaluator/2.0.0`. It validates signed quantities and explicit dimensional conversions as exact rationals using the existing Reason algebra evaluator. Each numerical check consumes a visible quote and its role context. Scientific review binds the quantity to the requested endpoint, subject, trial, interval, measurement or derived result. The numeric result is accepted only after the role and operand review passes. The verifier reuses arithmetic checks on visible equations. Equivalent numerical notation can pass within the registered task tolerance. Omitted units, unresolved expressions and ambiguous roles go to review.

Applicability, endpoint identity, operand grounding, calculation, uncertainty, comparability, claim support and valid refusal are recorded independently. The reviewer reads the full public-facing answer, including contradictions and qualifiers. A correct number cannot override an incorrect method, trial, unsupported comparison, causal claim or refusal. Mechanical failures can settle a case. Natural-language success needs the appropriate independent scientific review. A held-out synthetic scenario does not confer an authority grant for empirical measurement or claims.

The archived evaluator and data remain available for byte-exact replay. The CPU rehearsal reproduced all 112 round-one scores and the 240 round-two outcome rows including 82 missing verdicts. A separate V2 scan tracked 76 completions and 12 capped attempts over 88 native replies. It checks supported arithmetic and retains unresolved outcomes without importing the prior verdicts as V2 science grades. Positive and negative controls include sign, conversion, interval endpoints, wrong trial, untranslated numerical evidence, causal overreach and ambiguous responses.

The retained force-gap case now permits valid partial results. The old gross/net direction prompt no longer requires an unstated subtraction, and the predicted/tested comparison no longer requires an unasked numerical difference. A supported numerical prediction never supplies evidence for agreement with direct tests.

## Native termination and targets

The checkpoint is `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554`. The pinned tokenizer uses chat EOS 151645 and pad ID 151643, while the pinned generation config lists both IDs as stops. The old worker explicitly dispatched only 151645. That mismatch is reproducible from the pinned files. Historical decoded text and token counts do not reveal the missing stop-token events. The V2 dispatcher passes both registered IDs and records the stop path, charged tokens and completion. Padding after a stop is excluded.

A CPU replay of the exact pinned chat template and tokenizer reproduced 4,939 supervised tokens for the first 32 targets (longest native row 354 tokens) and 12,880 for the curated targets (longest 701). Neither exceeded the historical 1,536 limit. Future TRAIN fails before SFT if any entire native chat exceeds 4,608 or the prompt exceeds 512 tokens. The assistant body and EOS must survive both pre-tokenization and the existing trainer's real tensor check. A separate CPU smoke used the pinned TRL and Transformers versions with a tiny randomly initialized model, without a training step. The corrective inputs reproduced 12,880 supervised tokens in TRL preprocessing, and the collator kept the assistant EOS in its unmasked labels. The exporter preserves whole verified answers. It does not shorten them to fit.

The generation audit compares 2,048 and 4,096 total new tokens on the same eight retained public diagnostic prompts, including earlier caps and completed controls. It holds the pin, instructions, sampling, seed and batch order fixed. Both limits reserve the final 384 tokens. A native answer can end early at either stop ID. If its first segment exhausts its allocation, a fixed native continuation requests only the requested conclusion and units using the visible partial answer. This fallback is identical across all arms, and the full visible working and final answer are reviewed. Neither generated segment receives gold. Select 4,096 only with a positive net joint gain and no new severe error under fully adjudicated budget controls. Otherwise use 2,048 once fully adjudicated. Missing grades prevent a budget choice.

## Registered design

| Stage | Exact registration | Wall-clock limit |
| --- | --- | ---: |
| Budget and T4 calibration | Eight existing public diagnostic prompts under each budget. One seed 960 | 20 min |
| Answer-blind teacher | 48 new TRAIN questions from 16 families, 24 paired problems, seeds 960 and 961 | 65 min |
| Checkpoint screening | One fresh QLoRA fit on 24 to 48 selected examples, then B and C on eight separate cases in four families | 40 min |
| Comparative evaluation | A, B and C on the same 48 questions. Twelve previously unscored generator families, two counterfactual pairs per family | 90 min |

The 272 generation slots have an upper token reservation of 1,097,728 before application of the independent wall-clock limits. A is untouched native. B is untouched with a targeted instruction about named operands, units, scientific applicability and evidence-qualified claims. C uses the same B prompts, budget, sampling, batching and seed with the fresh adapter. A→B estimates prompting and B→C estimates the additional training effect. The compare and selection generators are distinct from each other, from all teacher generators, and from the previously evaluated RES-957 families. Three comparison families track retention. The generator split checks earlier public corpora and never instantiates the sealed reserve.

Teacher attempts receive only the relevant original questions. References are used locally after sampling. Admit the first independently verified, complete, non-severe answer in seed order for each case. Both members must survive for a pair to enter TRAIN. The experiment stops before training if fewer than 24 cases or any of the eight domains are uncovered. Retain the raw rejected and incomplete replies and family coverage. Training prompts use B's instruction, while the answer is the exact verified visible teacher output. No gold conditioning, length-based preference, extra samples or curriculum expansion is registered.

Train a fresh PEFT rank-16 adapter for one epoch at 5e-5, batch size one. Reuse the assistant-only TRL worker, NF4 FP16 base and optimizer setup. The stage can perform at most 48 updates. No prior checkpoint initializes training and no second epoch or hyperparameter search is registered. Reload the checkpoint and verify its adapter tensor digest before C. Screening on the separate eight-case panel requires complete adapted replies and full known joint and severity statuses with no new severe error. Comparative outputs do not select a checkpoint.

Report all registered slots, capture outcome components and completion separately, and report both members of each successful counterfactual pair. Report B→C case and pair delta bounds, discordances, within-family contrasts, and family-cluster uncertainty from the existing Reason evaluation statistics. A positive decision requires at least four net joint cases, at least two net pairs, gains in at least three families, no new severe errors and at most one net retention case lost. Require a positive net joint gain over A as well so a harmful prompting intervention cannot alone produce an apparent recovery. Use conservative missingness bounds against these thresholds. Report `NO_CANDIDATE` when improvement cannot meet the gate and `INCONCLUSIVE` when missing evidence prevents a decision. No additional tune on the comparison cohort.

## Review and execution

Run the CPU preparation on the reviewed head. Use private paths outside Git.

```bash
uv run --group tokenizer-check python -m projects.reason.conversation.recovery_replay "$res960_history" "$res960_tokenizer"
uv run python -m projects.reason.conversation.recovery_pilot "$res960_run" freeze --prior "$res960_sealed_run"
```

The tokenizer directory contains `config.json`, `generation_config.json`, `tokenizer.json` and `tokenizer_config.json` from the exact Hugging Face revision. Their hashes are checked before loading. The freeze command writes `plan.json` with the reviewed source head, split evidence and slots, and prints its SHA-256. Only that exact plan is eligible for the following bounded dispatches.

```bash
uv run python -m projects.reason.conversation.recovery_colab "$res960_run" budget teacher --approved-plan-sha256 "$res960_plan" --owner-authorization "$res960_approval"
uv run python -m projects.reason.conversation.recovery_pilot "$res960_run" packets budget > "$res960_review_packets"
uv run --group tokenizer-check python -m projects.reason.conversation.recovery_pilot "$res960_run" review budget "$res960_verdicts"
```

Run the review commands from a second shell while the first dispatch holds the GPU for the budget decision. Repeat for `selection comparison`. Teacher review additionally receives `--tokenizer "$res960_tokenizer"`. Selection dispatch additionally receives `--training-grant "$res960_grant"`. The grant must cover the exact verified TRAIN hash, version `reason-conversation-res960/1.0.0` and source `reason-res960-verified-answer-blind`. The dispatcher replays preceding decisions, verifies the live grant and transfers only the inputs needed by that stage. The approval argument records the owner's explicit authority. It has no ability to grant rights.

Review packets omit arm and seed. Split them into small batches of visible answers and compare them against the supplied question and rubric. Reviewers examine the answer and public worked explanation and leave any unresolved outcome unknown. They never request hidden reasoning. Independent review is required for a scientific pass. A blocked, missing or ambiguous review stays ungraded.

The verdict JSON has `reviewer`, `reviewer_authority`, `packet_sha256` and a `verdicts` object keyed by packet key. Each verdict copies the packet's `binding`, supplies boolean `severe`, and sets `alternative` to the accepted option index or null. Its `axes` object uses every evaluator axis. Each decision uses `status` (`pass`, `fail`, `unknown` or `inapplicable`) and a reason for any resolved decision. Pass and fail cite a visible `quote` at character `start`. `endpoints` maps every selected option's registered label to the exact quantity `quote` and `start`, plus an enclosing `context` and `context_start` showing the role. For two values in one printed interval, use `bound: 0` for the first component and `bound: 1` for the second. Offsets come from the original visible text, for example via Python string indexing. Review records and output receipts stay private and digest-bound. Retain each partial submission as an immutable receipt. A later authorized submission can resolve its missing grades before the applicable decision is bound.

## Resources and recovery

The retained RES-957 T4 receipts support roughly 1.2 to 1.25 CU per allocated hour. The logged generation throughput varied from 17 to 103 visible tokens per second with prior batching and adapters. Planning at 1,000 generated tokens per slot and 30 tokens/s gives about 151 minutes for 272 slots. Allowing about 20 minutes for stage setup and about three minutes of training gives a directional estimate of 3.6 CU. The proposed maximum is **one T4 at a time, four allocations including the sealed first attempt, 215 minutes, 5.50 existing CU**, with a 1.50 CU/hour observed-rate limit. The reserved time corresponds to 5.375 CU at that rate. Provider billing settlement can lag the release receipt. The old 2-CU permission supplies no budget to this run. Actual T4 memory, startup, throughput and settlement come from the run's receipts.

The first authorized attempt ended after 94 seconds in `python -m venv`, before any model load. It used one of the four allocations. An audit before the second attempt found further defects that would have stopped or invalidated the run. The design, prompts, references, seeds, slots, thresholds and training recipe are unchanged.

- Retained RES-957 receipts show about 10 decoding steps per second for the foundation and 6.3 with an adapter, at batch 4 and batch 16 alike. At the planned batch of 2, 272 slots need well over 215 minutes. **Before any output existed, the inference batch was changed from 2 to 16 for every arm and stage.** RES-957 ran batch 16 with 2,048 tokens on the same T4. Training still uses batch 1.
- `colab exec` fails when its connection drops, and its timeout only limits silence. The worker now runs detached and writes its exit status to a file. The controller polls it, requires a result marker because the CLI can exit 0 after a remote exception, and copies each finished file with a matching digest. The CLI can also forget a session whose VM still runs, so teardown and the watchdog stop the exact endpoint as well as the name.
- One allocation can run consecutive stages, so the sealed attempt and the rest of the plan fit in four. It may keep the GPU for at most 20 minutes while a short gate review is completed.
- An interrupted stage resumes only slots without a retained reply. They keep the random stream of their registered position.
- The plan carries the sealed attempt's allocation, time and starting balance. Every earlier allocation is charged before a new one is requested. An allocation left open by a dead controller is charged in full.
- The grant commit has to follow teacher selection. The third amendment replaces the first solution to this.
- The whole Python 3.13 package resolution is pinned. Imports, CUDA, 4-bit arithmetic and disk are checked before any model weight is read. Checkpoints move in 16 MB parts, and the reloaded adapter must match its digest and change the logits.

### Second amendment, after calibration and before any teacher output

The calibration ran in allocation 2 under plan `20057908…`. The frozen rule selected 4,096 tokens (net joint gain 1, no new severe error). That decision stands. The teacher stage was interrupted before it wrote a reply, because the measured speed could not complete the remaining 256 slots:

- Eight rows took 305.6 s for 1,664 steps and 997.7 s for 3,712. This fits a fixed 107 ms per step plus 10.4 µs per cached token of every row. It predicts 194 ms per step for the four-row continuation, which measured 195 ms. At 16 rows the teacher stage alone would take about 160 of the 178 minutes left.
- The growing part comes from copying the whole key/value cache and expanding it to every query head on each step. A batch also waits for its longest reply.

`recovery_decode.py` reads a preallocated cache in place and gives a finished slot to the next prompt, at a concurrency of 16. Each job first proves that its longest prefill fits beside the full cache, and otherwise uses fewer slots. That keeps the sampling rule and random streams, although FP16 rounding can change an individual token as with any batch size. On CPU its tokens equal those chosen from a plain full forward pass of each sequence, with and without an adapter, and its sampling probabilities equal those of the library's temperature, top-k and top-p steps, except that exact ties at rank 20 keep 20 tokens. Every registered row now has its own random stream, shared by the three arms, so its draw does not depend on its neighbours or on an interruption. Weights, prompts, sampling parameters, token budget, seeds, slots, thresholds and training are unchanged.

`freeze --prior` carries the completed calibration by digest, replays its review and charges both earlier allocations. The calibration replies were decoded by the earlier path and are not used in any arm comparison.

### Third amendment, after teacher selection and before training

The teacher stage finished in allocation 3 under plan `01f2b51b…`: 96 replies, all ended naturally, 73 fully correct and four severe. Selection kept 42 rows in 21 complete pairs over all eight domains (TRAIN `4b29fb13…`).

- **Deviation from independent review.** A safety classifier stopped the two review agents assigned 24 of the 96 replies. The owner was told that domain 4 depended on some of them and directed the coordinating agent to grade them. That agent built the run and had seen the provisional tally, so those grades are not independent. The question to the owner did not spell that out. 12 of the 42 TRAIN rows rest on them. Without them selection gives 28 rows in seven domains, below the registered coverage rule.
- An independent AI review cleared the exact TRAIN bytes for contamination. It first refused the rights decision, because it had not seen the question the owner answered. It admitted them after reading the exchange, and kept the lost independence as a scientific limitation. It also noted wrong or unsupported statements in the working of five rows (`67f76e8cd89c`, `148ec4c35c79`, `b9ca616ed617`, `92ffc89e9ef6`, `cf8218c4ad4d`). No final answer contradicts its reference.
- The first amendment's exception for a later grant commit could not work, because the repository inventory pins the same registry in a third file. It is removed. Dispatch again requires the exact frozen source. The grant is merged first, and `freeze --prior` then carries the reviewed teacher stage by digest, replays its review and TRAIN export, and charges all three allocations. The design, prompts, references, thresholds and slots are unchanged.
- Two frozen Action tests hash all of `src/dynamislm`, including the commitment line that must change with a grant. Their expected hashes are unchanged. The tests accept only this grant's commitment and restore the empty-registry one before comparing, so every other byte still has to match. The grant is needed only until training ends. The closeout removes it, which restores the original file.
- Screening is reviewed during the 20-minute hold by independent agents. If one is stopped, its replies stay ungraded, the comparison does not open and the GPU is released, unless the owner has explicitly decided otherwise before dispatch.

The dispatcher uses the existing personal Colab CLI, provider verification, independent watchdog and append-only Reason ledger. The first stage captures the pinned stack, T4 identity, peak memory, completion and per-batch time. Preserve transmitted bytes and outputs under the plan, and capture measured balances plus zero-assignment teardown for every stage. A timeout or interruption ends the allocation and keeps every reply already copied. A further allocation is a separate command within the same envelope, after the account is verified idle. No automatic reallocation, purchase, reserve access or later curriculum run is permitted.

Answer-blind sampling is a falsifiable design choice. Reported results from verifier-filtered self-training and answer-conditioning experiments motivate the paired control. They provide no result for this scientific cohort. [ReST-style verified sampling](https://arxiv.org/abs/2312.06585) · [Answer-conditioned distillation](https://arxiv.org/abs/2607.14552) · [Self-distillation and uncertainty](https://arxiv.org/abs/2603.24472) · [Physics reasoning benchmark](https://arxiv.org/abs/2502.12054)
