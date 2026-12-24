# RES-1028 — Science B1 baseline run

**Status:** run complete and graded. Disposition: the foundation's knowledge gap is real and only partly recovered by evidence, so adaptation stays justified as a hypothesis for B2. Development evidence only, with no qualification, release or training claim. **Mission:** RES-1028. **Protocol:** `projects/science/bank/b1-protocol.json` (frozen in RES-1027; its status stays `PROPOSED_NOT_AUTHORIZED`, because the authorization is recorded here, in the plan and in the ledger).

## Authorization

On 2026-12-24 the owner replied "yes proceed" to the B1 decision. The proposal they approved was one existing Colab T4, one allocation, at most 90 minutes and 2.0 CU, and no purchase. The authorization covers this inference-only run of the untouched foundation on the development bank. It does not grant training, data admission, protected-material access, publication or a second allocation.

## What runs

* **Model:** untouched `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554`, NF4 with FP16 compute, loaded by the unchanged RES-957/960 loader.
* **Requests:** 96 closed-book, 24 retention and 38 evidence-provided, 158 in all, rendered by `projects.science.benchmark`. Order: closed-book, then retention, then evidence.
* **Delivery:** native chat template, one user turn, no system prompt, at most 4,096 new tokens, and no closing turn. A reply that reaches the limit is recorded as finish `length` and is incomplete.
* **Sampling:** the provider's settings (temperature 0.7, top-p 0.8, top-k 20). Each slot has its own random stream, seeded `1028 × 1000 + position`, so batch size does not change any reply's sampling.
* **Prompt length:** measured with the pinned tokenizer: closed-book at most 119 tokens, retention at most 53, evidence at most 2,268. The registered cap is 2,304.

## Code

* `projects/science/b1_remote.py`: the remote worker. It reuses the unchanged RES-960 runtime check, loader, slot decoder and native termination check, and receives only rendered prompts.
* `projects/science/b1_run.py`: the controller. It reuses the RES-960 Colab transport for allocation, polling, mirroring, teardown and the independent watchdog.

No Reason module is changed. The RES-965 and RES-967 replays rebuild their payloads from those files, so editing them would break the verification of historical evidence.

## Caps and stopping

* **Watchdog:** the independent watchdog ends the session at 75 minutes. That keeps 2.0 CU by itself, even at the highest accepted rate of 1.5 CU/h and with a stalled controller.
* **Spend:** new work stops at the earlier of 71 minutes and the point where the observed rate would spend 1.9 CU, including four minutes for release.
* **Billing time:** elapsed time is the larger of the wall clock and the monotonic clock, so host sleep is charged. The release check charges the larger of the balance drop and elapsed time at the observed rate.
* **One shot:** an exclusive allocation directory and an empty ledger are required, so a second dispatch from the same plan is refused.
* **Release:** a verified release requires an idle account afterwards, at most 90 minutes and at most 2.0 CU spent.
* **Missing slots:** unfinished slots are reported as missing and never regenerated. No rerun, resampling or prompt change happens after any reply is seen.

## Reproduction

```sh
uv run --frozen --group tokenizer-check python -m projects.science.b1_run prepare "$TOKENIZER"
uv sync --frozen
uv run python -m projects.science.b1_run dispatch "$PLAN_SHA256"
uv run python -m projects.science.b1_run replay "$PLAN_SHA256"
```

`$TOKENIZER` is a directory holding the four pinned tokenizer files that `recovery_worker.tokenizer_audit` checks. The run directory is `/var/tmp/dynamislm-res1028/b1`, outside the repository. Replies and grades are sealed development records: they must not be used as training targets.

## Result

### Run

| Measure | Value | Cap |
|---|---|---|
| Allocations | 1 (verified T4 at 1.32 CU/h) | 1 |
| Allocated time | 30.1 min (setup 98 s, generation 1,550 s) | 90 min (watchdog 75) |
| Compute units | 0.59 balance drop (447.64 → 447.05); 0.66 at elapsed time × rate | 2.0 |
| Peak reserved GPU memory | 13.3 GB | — |
| Release | teardown verified absent; account read back idle | — |
| Slots retained | 158 / 158, none missing | — |
| Completion | 158 / 158 ended on the native stop; none reached 4,096 tokens | — |
| Reply length (median, max tokens) | closed-book 720 / 1,989; retention 148 / 298; evidence 1,006 / 2,863 | 4,096 |

The pre-dispatch review BLOCKED the first runner, `57701e8`. Its watchdog fired only at 90 minutes, and at the maximum accepted rate of 1.5 CU/h that would spend 2.25 CU if the controller stalled. The fix was `78596ed`: the watchdog fires at 75 minutes, host sleep counts toward elapsed time, and the release check charges elapsed time × rate. It was re-reviewed DISPATCH-READY before any allocation.

### Grading

* **Reviewers:** two AI reviewers with identical written instructions, on different models: reviewer A ran on Opus and reviewer B on Sonnet. That assignment is recorded here; the grade files themselves carry only the opaque reviewer letter. No human sign-off is claimed.
* **Calibration:** each reviewer first graded the 192 mechanical controls blind. Both passed with 0 errors among 96 positives and 0 among 96 negatives (limit 2 each). The controls test crediting stated content and refusing off-target content; they do not test severe-error detection.
* **Blinding:** reviewers then graded the 134 closed-book and evidence replies, shuffled under opaque ids. They saw the question, key points, severe errors and the reply, but not the condition or each other's grades. However, 32 of the 38 evidence replies refer to the excerpt, so for most evidence replies the condition was effectively visible.
* **Combination rule:** a grade stands only where both reviewers agree on the verdict and on severe. Every other case is AMBIGUOUS and never counts as correct. No third adjudicator was used.
* **Agreement:** the reviewers agreed on the verdict for 116 of 134 replies (86.6%), with Cohen's κ = 0.79. They agreed on both verdict and severe for 112 replies, leaving 22 AMBIGUOUS (18 closed-book, 4 evidence).
* **Missing grades:** none.

### Primary: closed-book (96 items)

| Measure | Result |
|---|---|
| Fully correct (complete, both reviewers CORRECT, numeric screen not failed) | **29 / 96 (30.2%)**; reviewer A alone 35, reviewer B alone 29; at most 35 if the 6 AMBIGUOUS replies that one reviewer graded CORRECT were credited |
| Both items of a concept pair fully correct | 4 / 48 |
| Primary (a) vs generalization (b) items | 18 / 48 vs 11 / 48 |
| Severe error, agreed by both reviewers | 27 / 96; up to 40 counting the 13 AMBIGUOUS replies that one reviewer flagged |
| Agreed verdicts | CORRECT 29, PARTIAL 18, INCORRECT 31, AMBIGUOUS 18 |
| Key-point grades in agreed replies (reviewer A's point grades) | PRESENT 147, ABSENT 42, CONTRADICTED 43 |
| Numeric reference screen | 23 / 29 |
| Retention probes (deterministic) | **24 / 24** |

By domain (fully correct, closed-book):

| Domain | Result |
|---|---|
| Biomechanics | 6/12 |
| Measurement | 6/12 |
| Strength and power | 6/16 |
| Neuromuscular | 3/10 |
| Statistics | 3/10 |
| Exercise physiology | 2/10 |
| Signal processing | 2/8 |
| Football field testing | 1/12 |
| Modelling and training load | 0/6 |

By dimension:

| Dimension | Result |
|---|---|
| Factual | 4/8 |
| Mechanistic | 4/9 |
| Claim | 2/5 |
| Uncertainty | 3/8 |
| Methodological | 3/10 |
| Applicability | 2/8 |
| Generalization (all b items) | 11/48 |

By source support, VERIFIED groups score 25/82 and REVIEW_REQUIRED groups 4/14. The comparability subset scores 5/18, against 24/78 for the remaining items.

The agreed severe errors cluster in a few kinds, all mistakes a practitioner would act on:
* reversed signs or directions (onset timing, ICC and sample heterogeneity, phase force signs);
* wrong formulas or units (MDC95 without √2, best-versus-worst sprint decrement, a VO₂ unit slip);
* pooling or ranking values from non-comparable methods or estimators;
* contested accounts stated as settled (elastic-energy dominance, no interference effect, an evidence-supported ACWR band, with citations that appear to be fabricated).

### Secondary: evidence access (38 matched items)

| Measure | Closed-book | Evidence |
|---|---|---|
| Fully correct | 14 / 38 | **19 / 38** |
| Changed by evidence | — | 8 gained, 3 lost, net **+5** |
| On the 27 items graded unambiguously in both conditions | — | 6 gained, 1 lost (S03b) |
| Excluding the four near-verbatim groups (30 items) | 14 / 30 | 16 / 30, net +2 |
| Both pair items correct | — | 6 / 19 |
| Severe, agreed | — | 9 / 38 |
| Numeric screen | — | 12 / 14 |

This measures knowledge access, not learning. Of the 24 matched items the foundation misses closed-book, evidence recovers 8, and 3 items that were correct closed-book are not correct with evidence. Four of these 11 changes rest on an AMBIGUOUS grade: the gains N04b and F04a (AMBIGUOUS closed-book) and the losses S05b and M06b (AMBIGUOUS with evidence). Only the S03b loss is agreed by both reviewers.

In four groups (S02, S06, F04, S07) the B0 protocol flagged that the excerpt states the answer almost verbatim. Those groups supply 3 of the 8 gains (S02a, F04a, F04b). Without them, evidence moves the remaining 30 matched items from 14 to 16 fully correct, a net gain of 2. The evidence effect is therefore small, and most of it is access to near-verbatim answers.

### Judgment for B2

The protocol's stopping rule says to stop before B2 and recommend retrieval if the foundation already answers most closed-book items correctly, or if evidence recovers most of its errors. Neither holds.
* **Closed-book:** 30% of items are fully correct, a severe error appears in at least 28%, and both items of a pair are right for only 4 of 48 concepts.
* **Evidence:** a decision-record excerpt fixes 8 of 24 matched failures, 3 of them in near-verbatim groups. Three answers that were correct closed-book are not correct with evidence, and only one of those losses is agreed by both reviewers.
* **Robustness:** the conclusion holds under the most favourable reading. Crediting every AMBIGUOUS reply as correct gives at most 47 of 96 closed-book, still not a majority, and evidence then recovers at most 9 of 24 matched failures.

**Adaptation therefore stays justified as a hypothesis for B2.** The lowest closed-book scores are in:
* football field testing (1/12);
* modelling and training load (0/6);
* exercise physiology (2/10);
* signal processing (2/8);
* generalization items (11/48).

Evidence was not measured for several of those groups, so whether retrieval would close their gap is unknown.

This does not show that adaptation will help, and B1 does not establish what kind of knowledge is missing. Failures occur in every dimension, factual items included: 4 of 8 primary factual items are not fully correct. The dimension is a label on the item, not a diagnosis of the error. The agreed severe errors are mostly wrong methods, signs, units, comparability decisions and overstated claims. RES-957 and RES-967 showed that supervised training can lower loss while reasoning gets worse. B2 must target these error kinds with reviewed full explanations. B3 must keep an evidence-provided untouched arm as a comparator, because retrieval recovered part of the gap at no training cost.

### Limitations

* **Single run:** one sample per request at the provider's sampling settings, with a single seed and no repeated runs. Pair and domain counts are small, so intervals are wide.
* **Grading:** AI reviewers only, both from one model family, with no human sign-off. Calibration did not test severe-error detection. Treating the 22 AMBIGUOUS replies as not correct is a deliberate lower-bound convention.
* **The bank's own conventions:** about half the groups are anchored to this repository's decision records, for example onset as baseline plus 5 SD and integration starting in verified quiet standing. A "miss" there can be a defensible alternative convention rather than missing knowledge. The REVIEW_REQUIRED and comparability subsets are reported separately.
* **Blinding:** evidence replies can reveal their condition. Questions were authored with knowledge of the domain but before any reply was seen.
* **Development material:** the bank is now exposed development material. It cannot serve as qualification material, and these replies and grades must never become training targets.

### Sealed records

The records are held outside the repository, under `/var/tmp/dynamislm-res1028/`. Paths below are relative to that directory.

| Artifact | SHA-256 |
|---|---|
| `b1/plan.json` | `bbd98058dce3620ffa063425272bcd5aa814d440d5d65d4077750500f8fbd28b` |
| `b1/ledger.jsonl` | `d6248a459522614501f12fbf80f244fc5ee8a9a01000f9092174c6cd16cae57d` |
| `b1/replies.json` | `806afb70665571dc78270184a1663ae6de98fbd54d8da724dc867f6278577688` |
| `b1/closed_book.jsonl` | `ef728deac150ac23b02e02f65ae256e12fc578eba3ae90ed584440eeb34f185a` |
| `b1/retention.jsonl` | `0afbd6d97e18a6abc646845a6e46ba514fc4ed46eaeaef5aa3c71ec15a655ce0` |
| `b1/evidence.jsonl` | `58ca0a5e94b948bfe0b7a6abc4ad359316f526e503677a2a8e08a8924e214ac6` |
| `grading/packets/INSTRUCTIONS.md` | `ba2cf9c2aa6b982e4fda7272e5cd31cb55deed2e0874d11c929121f34d52ae15` |
| `grading/reviewer-A-calibration.jsonl` | `f650e8b156777e4c879972104b4a253e23b61651b560d7a1b1f34a9c8e45e83b` |
| `grading/reviewer-B-calibration.jsonl` | `5d1d4ae6713cc868d628a380df5e51832a1b61841d445692bd0d692a11f87efd` |
| `grading/reviewer-A-replies-12.jsonl` | `0ba3f34fa0338bb53e6ce7d9c80a0ab88941bd07a4e32e1403237596bf0eaa9f` |
| `grading/reviewer-A-replies-34.jsonl` | `d7224fdd0cbce37cbb51b29cd5d9bf42afead39863e5613c2b5d1fcc42c7c5ff` |
| `grading/reviewer-B-replies-12.jsonl` | `9a03fed92b008d35626267ab3da86ba2e4968697c7c0bdc95a5c5d7f7b68b14d` |
| `grading/reviewer-B-replies-34.jsonl` | `15dc1a69f52757bf76b14d23b77ca712f9fe50b7a34006457c3e8f00fcba3af3` |
| `grading/keys/analysis.json` | `7e1638b52c6ff3099c02b3c6f2169d60ec64d802223d4780e0b00cf290501a03` |
| `grading/keys/deterministic.json` | `c2b8d404bca6b8b347a3f91dd72c7328a9b545d7bad67aa347129e6c25b46365` |

A byte-identical copy, including the dispatch log, is kept with the other DynamisLM evidence at `~/.local/share/dynamislm-evidence/RES-1028/`.
