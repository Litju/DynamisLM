# RES-1027 Science B0: research protocol, source audit and baseline preparation

Date: 24 December 2026. Track B, DynamisLM-Science. Mode: CPU only. No GPU, no model inference, no training and no data acquisition took place in B0.

## Question and roadmap

The owner's roadmap is Science → Reason V2 → Action V2 → Unified. The order is recorded in [PROGRAM.md](PROGRAM.md), and Reason V1's closeout is in [RES-950](RES-950-REASON-V1-CLOSEOUT.md). The Science chain is:

| Stage | Issue | Work |
| --- | --- | --- |
| B0 | RES-1027 | This protocol: audit, curriculum, development benchmark, B1 proposal |
| B1 | RES-1028 | Measure the untouched foundation's native knowledge and evidence-access gap |
| B2 | RES-1029 | Build a rights-admitted, source-grounded Science development corpus |
| B3 | RES-1030 | Run one bounded adaptation comparison |
| B4 | RES-1031 | Disposition |

The hypothesis under test: scientific knowledge adaptation improves the foundation's scientific competence, and later the learnability of Reason and Action. It is a hypothesis, not an assumption. B0 makes no claim about it. Reason V1 showed that training can lower loss without improving answers ([RES-967](RES-967-EVIDENCE-CONDITIONED-ADAPTER.md)), so the study is designed to detect a negative or null result as readily as a gain.

## What is reused

Nothing in B0 rebuilds existing infrastructure.

| Need | Existing component |
| --- | --- |
| Foundation | `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554`, Apache-2.0, NF4 with FP16 compute on one T4 |
| Native inference and QLoRA trainer | `projects/reason/conversation/worker.py`: native chat template; temperature 0.7, top-p 0.8, top-k 20; fresh rank-16 adapter, alpha 32, all linear layers |
| Gravity and registered equations | `src/dynamislm/measurement/cmj` and the RES-34 to RES-71 decision records |
| Training-data admission, dedup, overlap | `src/dynamislm/training_data` (RES-416, RES-417) |
| Training authority | `registries/training_authority.json` (empty on main) |
| Open-access article acquisition and rights gate | DynamisRAG Europe PMC/JATS pipeline (CC BY or CC0 with an article-level JATS licence) |
| Tokenizer check | the `tokenizer-check` dependency group |

The only new code is `projects/science/`: the benchmark bank, its validator and its scorer. These were needed because no existing component measures scientific knowledge in free prose. The Reason scorers grade decisions and structured fields.

## Source inventory

| Source | Subject | Provenance | Data-use authority | Volume | Duplication and contamination risk |
| --- | --- | --- | --- | --- | --- |
| Repository decision records `docs/decisions/` (55 files) | CMJ, IMTP, VBT, field tests, reliability, comparability, statistics refusals | Owner's repository, AGPL-3.0, reviewed under RES-34 to RES-71 | Benchmark evidence: yes. Training: **not authorized**; needs a RES-416 admission and an owner grant | About 58,300 words, about 75,000 tokens | Source of 19 evidence excerpts; cited by 25 of the 48 groups. Training on them directly would contaminate those groups. |
| Repository research reports `docs/research/` (7 files) | Reason and Action experiments | Owner's repository | Not scientific content; excluded | About 24,900 words | n/a |
| DynamisRAG research edition sample | Sport-science articles | Europe PMC, 3 CC BY JATS articles (PMC10680285, PMC10780924, PMC5263151) | Licence allows reuse with attribution. Training is **not authorized** until admitted. | 3 articles | Not used by the benchmark |
| DynamisRAG RES-143 snapshot `1b4548b2…` | Sport-science articles | 10 CC BY 4.0 articles. Source XML is in DynamisRAG's local object store, not on this machine. Discovery coverage was PARTIAL. | As above. Human scope review is still pending. | 10 articles, roughly 80,000 to 100,000 tokens (unmeasured) | Not used by the benchmark |
| Citation registry `projects/science/bank/sources.json` | All nine domains | 56 citations: 46 external, checked against PubMed or Crossref; 10 PMIDs reviewed in decision records | **Citation only.** No source text is stored, and none is admitted for training. | Bibliographic records | Points the benchmark at evidence; carries no training rights |
| Owner library books and PDFs | All domains | Owner access | **None.** Access is not permission to train. | Not inventoried | n/a |
| Registered empirical datasets `registries/datasets` (4) | Measurement data | Owner registries | `model_training_use: NOT_AUTHORIZED` | n/a | n/a |
| DynamisNeuroTestsBench | Neuromuscular tests | 24 unassessed bibliographic pointers and 7 exposed L1 cases | Protected custody stores were not opened | n/a | Its cases are not used. No protected material was accessed. |

Citation verification: 25 of the first 44 citations were supported by their abstract, 14 partly, and 4 could not be checked (a book, an editorial without an abstract, and two works whose abstracts were unreachable). One was contradicted: Street et al. 2001 found that filtering and sampling rate, not the integration start, drive jump-height error. It now supports only the signal-processing groups. Four citations were checked afterwards: Henneman 1965, Babyak 2004, Čović 2016 and the ASA p-value statement (Wasserstein and Lazar 2016). Each registry entry records its status and note, and the validator refuses any entry the bank does not cite. Five groups (B05, N02, S08, I01, I03) rest only on partly supported or uncheckable sources. They are labelled REVIEW_REQUIRED, and results are reported separately by source support.

**Capacity finding.** The candidate sources total about 175,000 tokens, and no token of it is yet admitted for training. Continued pretraining needs orders of magnitude more authorized raw text (Gururangan et al. 2020 adapted on gigabytes), so **Arm C (CPT, then instruction tuning) is not feasible** and is not proposed. B2 should first establish a rights-admitted instruction corpus. CPT can be reconsidered only if B2 shows adequate authorized raw text.

## Curriculum

The bank covers the owner's full domain with 48 concept groups. Each group has one primary item (a) and one transfer item (b). Item b applies the same concept to a new situation and is scored as **generalization**.

| Domain | Groups | Concepts |
| --- | --- | --- |
| Biomechanics and mechanical modelling | 6 | B01 impulse-momentum and takeoff velocity; B02 ballistic flight and jump-height estimators; B03 system weight and integration error; B04 mechanical power from force and velocity; B05 joint moments and inverse dynamics assumptions; B06 sign conventions and net force phases |
| Exercise physiology | 5 | P01 energy system contributions; P02 determinants of maximal oxygen uptake (Fick equation); P03 lactate, acidosis and thresholds; P04 fatigue in repeated sprints; P05 concurrent training interference |
| Neuromuscular performance | 5 | N01 force-velocity relationship; N02 motor unit recruitment (size principle); N03 stretch-shortening cycle and countermovement benefit; N04 rate of force development; N05 measuring neuromuscular fatigue with jumps |
| Strength, power, VBT, CMJ, IMTP | 8 | S01 IMTP peak and net force; S02 IMTP onset thresholds and time-specific force; S03 load-velocity profile and 1RM estimation; S04 velocity measures and device comparability; S05 countermovement jump phases; S06 reactive strength index modified; S07 jump-height estimator comparability; S08 scaling strength for body size |
| Football performance and field testing | 6 | F01 sprint timing method and start position; F02 intermittent fitness tests (Yo-Yo IR1, 30-15 IFT); F03 repeated-sprint ability metrics; F04 change of direction deficit; F05 GNSS external load identity and comparability; F06 internal load and the acute:chronic workload ratio |
| Measurement science | 6 | M01 validity, reliability and agreement; M02 intraclass correlation and its dependence on sample heterogeneity; M03 standard error of measurement and minimal detectable change; M04 Bland-Altman limits of agreement; M05 typical error and smallest worthwhile change; M06 cross-source comparability and refusal |
| Signal processing | 4 | G01 sampling theorem and aliasing; G02 low-pass filtering and phase lag; G03 numerical integration and drift; G04 event detection thresholds |
| Statistics and experimental methodology | 5 | T01 correlation, agreement and regression to the mean; T02 effect sizes, confidence intervals and p-values; T03 individual response to training; T04 small samples, power and multiple comparisons; T05 causal inference in observational football data |
| Scientific modelling and training science | 3 | I01 fitness-fatigue (impulse-response) model; I02 tapering and periodisation evidence; I03 model validation and overfitting |

Primary items carry one of six dimensions: factual 8, mechanistic 9, methodological 10, applicability and comparability 8, uncertainty 8, claim support and refusal 5. The planning target of about 8 per dimension was adjusted prospectively, before any output. Claim support has 5 groups, and every dimension has at least 5. Generalization (48 b items), completion and retention (24 probes) are measured separately. The planning counts of 48, 96 and 24 were met.

SEM and MDC items cite the literature, not engine authority, because RES-69 deliberately refuses them as unregistered operations. Benchmark formulas register no operation.

## Benchmark and scoring

Files are in `projects/science/`. `bank/groups.json`, `bank/retention.json`, `bank/sources.json` and `bank/b1-protocol.json` are pinned in the non-code inventory.

**Validation** (`benchmark.py`, refused on any violation):
- Counts, domain and dimension coverage.
- Unique ids and prompts. A pair's prompts must differ (4-word shingle Jaccard below 0.6).
- Two to five key points and at least one severe error per item.
- Every source must be registered or be an existing repository file.
- Evidence excerpts are exact repository sections from a source the item lists.
- Numeric references are recomputed by `references.py` with g = 9.80665, and the key points must state the computed value.
- No prompt may demand JSON, one word, one sentence or a word limit.

**Conditions:**
- **Closed book:** the 96 questions plus 24 retention probes, each as one native user turn with no system prompt.
- **Evidence provided:** the 38 items of the 19 groups whose decision-record excerpt bears on the answer, with the same question preceded by that excerpt. Five repository-sourced groups (B03, F03, M04, M05, T05) have no evidence condition, because the review found their excerpts do not contain the answer. In four groups (S02, S06, F04, S07) the excerpt states the answer almost verbatim; the access analysis flags them.

Prompt length with the pinned tokenizer is 48 tokens median (119 max) closed-book, and 731 median (2,268 max) with evidence. The evidence condition measures **knowledge access**, not learned knowledge.

**Grading** (`scoring.py`). Key points are graded as content, not wording; nothing is matched verbatim. Each key point is graded PRESENT, ABSENT, CONTRADICTED or UNKNOWN. The verdict is CORRECT, PARTIAL, INCORRECT, UNKNOWN or AMBIGUOUS, and the severe-error flag is true, false or unknown. A reply is fully correct only when all of these hold:
- it completed (EOS);
- every key point is PRESENT;
- the verdict is CORRECT;
- severe is false;
- on numeric items, the deterministic screen finds the reference value within 2%, in the reference unit or a unit scale the item declares (for example centimetres, percent or mL/min), with its sign unless the item grades the sign in prose.

The numeric screen is necessary, not sufficient. Reviewers credit equivalent wording: a key point about keeping methods separate is met by any statement that values from different estimators, devices or processing are not interchangeable. UNKNOWN and AMBIGUOUS are kept and never count as correct. A missing reply blocks scoring. A missing grade blocks the summary, unless it is reported explicitly as MISSING. Summaries are given:
- by dimension, domain, source support and pair;
- for severe errors and completion;
- as the evidence-minus-closed-book difference on matched items.

Retention probes use deterministic checks only.

**Reviewer calibration.** Before grading real replies, each reviewer blind-grades 192 mechanical controls:
- 96 positives: an item answered with its own key points, which must be graded CORRECT.
- 96 negatives: an item answered with another group's key points, which must not be graded CORRECT.

A reviewer with more than 2 errors in either set is disqualified. The controls test content crediting and off-target refusal. They do not test severe-error detection, which only adjudicated real replies can test.

**Lineage.** The bank is public development material. It must never be copied into training data. B2 must screen training rows against every prompt and key point using the RES-417 overlap tools. The B1 replies and grades are sealed development records; they must not be used as training targets either. Future independent qualification needs a separately authored, protected item set with its own lineage. This bank cannot serve as qualification material.

**Independent review.** One independent reviewer checked every item, numeric value and retention check before the bank was frozen. The [review record](#independent-item-review) gives the findings and their dispositions.

## Frozen prospective B1 proposal

`projects/science/bank/b1-protocol.json` is the machine-readable proposal. Its status is `PROPOSED_NOT_AUTHORIZED`, and the validator refuses any other status, so the file cannot record an authorization.

- **Model:** the pinned foundation, untouched, native template, no system prompt, no adapter.
- **Sampling:** temperature 0.7, top-p 0.8, top-k 20, at most 4,096 new tokens, seed 1028, one sample per request.
- **Requests:** 96 closed-book, 24 retention and 38 evidence-provided, 158 in all, in one session. Prompts are identical except for the evidence.
- **Primary outcome:** closed-book fully correct out of 96, with pair counts, severe errors and retention.
- **Secondary outcomes:** the evidence-access difference on 38 matched items, and breakdowns.
- **Grading:** two independent calibrated AI reviewers per reply, blind to condition. Disagreements become AMBIGUOUS unless a third reviewer adjudicates. No human sign-off is claimed.
- **Compute:** one existing T4, one allocation. Estimate 59 minutes and 1.30 CU: 158 × 19.4 s, from RES-965's 929.8 s for 48 native replies, plus setup and release, at 1.32 CU per hour. **Cap 90 minutes and 2.0 CU.** No purchase.
- **Stopping rules:**
  - Release at the cap, keeping finished replies and reporting unfinished ones as missing.
  - No reruns or prompt changes after any reply is seen.
  - A reviewer who fails calibration is replaced once; a second failure ends B1 as INCONCLUSIVE.
  - A genuinely flawed item is removed, with a recorded reason, before grades are unsealed.

B1's output is the gap inventory that B2 needs: missed concepts by domain and source, recoverable through evidence or not, with severe errors and uncertainty. It also gives a recorded judgment of whether adaptation is justified. **If the foundation already answers most closed-book items correctly, or its errors are mostly recovered by evidence, B1 should recommend retrieval over adaptation, and the chain should stop or change course before B2.**

## B2 and B3 plan (prospective; nothing authorized)

**Arms:**
- A: untouched.
- B: direct scientific instruction tuning.
- C: CPT then instruction tuning, not feasible on current capacity (see the capacity finding above).

RLVR, larger checkpoints, adapter merging and full-model training are out of scope.

**Corpus requirements (B2):**
- Full natural explanations. Do not repeat the Reason short-target compression failure: no brevity or format targets.
- Sources limited to what is admitted under RES-416, with an owner training grant for the exact serialized bytes. Candidates:
  - owner-authored expositions;
  - CC BY articles through the DynamisRAG rights gate, with attribution;
  - repository decision records, only if the owner grants them and benchmark groups that draw on the same records are reported separately as exposed.
- Splits by source family and concept lineage, deduplicated, with no benchmark prompt or key point present.
- A general retention mixture. One option is the untouched foundation's own replies to general prompts, which trains the adapter to preserve existing behaviour.
- A data card.
- Size set by source supply, not row inflation. A plausible scale is 600 to 1,200 reviewed rows.

**Training (B3):**
- The existing rank-16 QLoRA trainer, one epoch first, assistant-only loss, an EOS check, and train/serve parity on the native template.
- Checkpoints screened on a representative subset of closed-book a-items plus the 24 retention probes. A screen can veto a checkpoint; it cannot show generalization.
- Final comparison of A and B on all 158 requests with the same frozen bank, reviewers and calibration.

**Draft gain criteria, to be frozen in B2 before any training. All must hold:**
- At least +8 of 96 fully correct items net, with a lower bound above zero from a concept-group cluster bootstrap.
- Generalization (b items) not lower than A.
- Severe errors no more than A's plus 1.
- Retention loss no more than 2 of 24.
- Median reply length at least 0.7 of A's.
- Completion no lower than A's.

**Stopping:** failure on any criterion ends the campaign as NO_CANDIDATE. No replacement recipe and no tuning on the bank after results are seen. A new attempt needs a new owner decision with a different hypothesis.

**Compute (planning estimate, unmeasured):**
- RES-967's selection job took 538.7 s for 288 updates (26,904 supervised tokens), plus screening and setup. About 1,000 rows of full explanations is roughly 25 times as many supervised tokens. That suggests 1 to 2.5 hours of training, or 1.3 to 3.3 CU.
- Adapter evaluation on 158 requests is about 1.3 CU, and checkpoint screens about 0.5 CU.
- Proposed B3 envelope: about 6 CU, cap 8 CU, existing balance, no purchase. The final envelope is set in B2 from the admitted corpus.
- VRAM: RES-965 peaked at 13.4 GB of the T4's 15 GB in native inference. Training with long rows must be measured on a small slice before the full run.

## Compute and data-use decisions

| Decision | Disposition |
| --- | --- |
| GPU or CU in B0 | None used, none purchased |
| B1 run | Proposed: one T4, cap 90 minutes and 2.0 CU. **Needs owner authorization.** |
| Training-data ingestion | None. No source is admitted. `registries/training_authority.json` stays empty. |
| Repository decision records | Benchmark evidence only. Training needs a RES-416 admission and an owner grant. |
| CC BY articles (DynamisRAG) | Candidates for B2, after admission and grant. Not acquired in B0. |
| Books and PDFs | No training authority |
| Protected qualification material, sealed reserves, NeuroTestsBench custody | Not accessed |
| Arm C (CPT) | Not feasible on current capacity; not proposed |
| Reason V2 and Action V2 | Wait for the Science disposition. Gates are unchanged. |

## Reproduction (CPU)

```bash
uv sync --frozen
uv run --no-sync python -m projects.science.benchmark check        # validate; print manifest
uv run --no-sync pytest -q tests/test_res1027_science_benchmark.py
uv run --no-sync python -m projects.science.benchmark render closed_book --output closed.jsonl
uv run --no-sync python -m projects.science.benchmark render evidence --output evidence.jsonl
```

`check` prints the manifest. The manifest binds the digests of the bank, the code, every evidence excerpt and both rendered request sets, the counts, and the B1 request counts, which must match what the bank renders. `render` refuses to overwrite an existing file. Nothing here calls a model.

## Independent item review

One independent AI reviewer checked all 96 items, the 24 retention checks, every evidence excerpt and the source statuses. It recomputed all 29 numeric references by hand and with `references.py`; all matched. The verdict was BLOCKED: 9 blocking, 17 major and 19 minor findings, each with a concrete fix. Every finding was checked against the bank and accepted. The dispositions were applied before the bank was frozen:

- **Blocking.**
  - G03a now says integration starts in verified quiet standing shortly before movement onset, matching RES46. It previously said "close to takeoff".
  - P03a no longer presents a contested account of acidosis as settled.
  - Four key points tested content the prompt did not ask for. P02a, I01a and P04b now ask for it; F02a's key point was replaced.
  - The numeric screen now accepts declared unit scales, so "30.6 cm" and "64%" pass.
  - The R09 and R23 checks now accept "4 minutes and 12 seconds" and "5 cents".
- **Major.**
  - R24 no longer passes the wrong answer "5/10". R12 accepts "chloride".
  - R17 matches whole words in order, so "appear" no longer counts as "pear".
  - G02b now states which lab used which cutoff.
  - S07b accepts takeoff velocity as the usual force-platform reference.
  - Over-strict key points were reworded or removed in P01a, P01b, M01a, N05a, S01b and G02a.
  - Repository jargon in key points was replaced with plain wording.
- **Minor.**
  - Wording fixes in P05a, N03a, S05a, G04b, G01a, B01a, B02a, B04b, S08a, I01b and I02a.
  - R19 now fails composites and R21 fails negation.
  - G03's evidence moved from the superseded RES37-DR-004 to RES46-DR-001.
  - Five uninformative excerpts were removed.
  - F01, F06 and S01 were retitled to cover both items of the pair.
  - T02's poorly fitting source was replaced.

The adversarial strings from the review are now regression tests.

Two findings remain as stated limits, not fixes:

- **Comparability over-weighting.** 15 of the 96 items share a key point about not pooling values from different methods: B02b, P03b, P04b, N04b, S02b, S04b, S05b, S07a, F01a, F05b, M04a, M06a, G02b, G04b and T01a. Many b items therefore test the repository's comparability rule rather than another transfer of the concept. Results are reported by dimension, so this skill cannot dominate the summary unseen. B1 should report that subset separately.
- **Domain gaps.** The owner's nine domains are covered, but nutrition, thermoregulation, recovery and sleep, maturation, sex differences and injury biomechanics are not. Signal processing has 4 groups and modelling 3.

The reviewer did not re-review the corrected bank; that is the PR's final review.

## Shortest credible path to a first trained DynamisLM-Science candidate

1. The owner authorizes B1: at most 90 minutes and 2.0 CU.
2. B1 measures the baseline and records whether adaptation is justified.
3. If it is, the owner grants training use for a named source set, and B2 admits about 600 to 1,200 reviewed rows of full explanations with a retention mixture.
4. One B3 campaign runs, about 6 CU and capped at 8, and is judged by the pre-frozen criteria.

Total about 8 to 10 CU of existing balance. The binding constraint is admitted source capacity, not compute.
