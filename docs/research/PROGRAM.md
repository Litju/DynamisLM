# DynamisLM research program

Updated 2 January 2027. The [program consolidation](#program-consolidation-30-december-2026) set this structure.
The Linear project DynamisLM (team Research) schedules the work. This file records the
program and its closed results. It changes no historical result, threshold, hash or fixture.

**Research question.** How can compact language models acquire domain-specific
scientific knowledge, develop mathematical and scientific reasoning, interact
with deterministic computational instruments, and generalize to unseen
scientific problems?

**Domain.** Football performance science, with transferable biomechanics, exercise
physiology, measurement science, statistics, signal processing and computational
modelling. The sealed [V2 constitution](../architecture/SCIENTIFIC_CONSTITUTION_V2.md)
sets the scope: elite men's senior first-team football in a top domestic division. A
[prospective V2.1 note](../architecture/SCIENTIFIC_CONSTITUTION_V2_1_PROSPECTIVE.md)
describes a wider knowledge domain and does not change V2.

The program keeps four things apart:

1. Learned model capability.
2. Deterministic scientific computation (RES-69, RES-70, RES-71).
3. External evidence retrieval.
4. Scientific validity and empirical applicability.

## One integrated model

DynamisLM develops one specialist scientific language model. It learns four capabilities
jointly. Each is evaluated and reported by itself. None is a separate checkpoint
program, and none must finish before another starts.

| Capability | What is measured |
| --- | --- |
| Science | Domain knowledge, measurement identity and evidence use |
| Reason | Derivation, assumptions, uncertainty and multistep explanation |
| Action | Choosing, calling and declining registered tools |
| Decision | Choosing under uncertainty, cost and stopping rules |

The program builds on existing assets:

| Asset | Role |
| --- | --- |
| `Qwen/Qwen3-4B-Instruct-2507`, untouched | Current foundation and experimental control |
| Five-layer corpus pipeline, L0–L4 (`projects/football`) | Sources, authority and supervision, with lineage |
| BioSynGen scenarios and qualified empirical datasets | Synthetic worlds and measured summaries, each within its verified rights |
| Registered engines in `src/dynamislm` | Sole authority for numbers, units and comparability |
| Decision models from DynamisNeuroTestsBench (RES-958) | Exact expected-loss, robust and stopping references |
| [`projects/harness`](../../projects/harness) and [`skills/`](../../skills/README.md) | Charter, ledger, decision and task procedures |

## Roadmap

| Milestone | State | What finishes it |
| --- | --- | --- |
| M1: Scientific infrastructure and data | Engines and development corpora in place. Formal corpus freeze (RES-418) blocked by RES-412 | A reproducible corpus with rights and a contamination receipt |
| M2: Reliable training and inference | FP16 recipe qualified on CPU for development | The formal training gate RES-421. The decoder is qualified, and precision and decoding effects are measured |
| M3: Integrated learned capabilities | **Current.** [RES-1110 integrated supervision](#integrated-scientific-capability-acquisition-res-1110-m3) | A favourable development result that the owner accepts as a candidate |
| M4: Independent scientific qualification | Model testing is conditional on a candidate. PSE V1 stays `SCIENTIFIC_NO_GO`, and the formal M1 and M2 gates depend on it | A confirmatory study and an independent human review |
| M5: Model release and ecosystem integration | Conditional on M4. Dissemination runs independently | An owner publication decision on the exact artifact |

**Critical path.** Favourable integrated development result → accepted candidate →
independent qualification → release. No candidate exists.

**V2.5 (RES-1095), inference only. Decided on 31 December 2026: `NO_EFFECT_SHOWN`.** It followed
the [RES-1094 audit](#res-1094-forensic-audit). The step-57 adapter fails in FP16 as well as in NF4.
FP16 removes about two thirds of its unfinished explanations. The planning measure proved unfair
between the two models and cannot show whether its decisions got worse. The
untouched foundation stays the control, and no candidate exists. See the
[result](#v25-serving-study-res-1095).

**V2.6 (RES-1107), integrated adaptation.** The adapter taught to check first solved
103 of 288 comparison pairs. Both untouched controls scored zero. Neither trained arm met the
required reliability floor. See the [result](#v26-integrated-adaptation-res-1107).

## Integrated scientific capability acquisition (RES-1110, M3)

**Development study, 2 January 2027.** Does redesigned supervision outperform
the corrected action-heavy control on reliable planning and scientific generalization?
[RES-1110](https://linear.app/alignerr-cmj/issue/RES-1110) supersedes the proposed LR
search below. All closed results stand.

### Execution result on 2 January 2027

**INCONCLUSIVE. The prompted-control gate closed before either fit.** RES-1110
remains In Progress. The owner accepted the two blind corpus samples by self-report.
Independent review checked both grants, sources, restrictions, TRAIN ancestry and
exclusion evidence. The single authorized allocation has ended. Both grants are
revoked. No trial checkpoint, A versus B comparison, fresh confirmation or candidate
exists. A new allocation would require separate authority. Do not rerun this charter.

The Tesla T4 applied two disposable FP16 qualification updates on the 20 longest
A examples. Their losses were 2.513 and 2.475 on different batches. Gradient norms
were 4.24 and 4.22. Reloaded and disabled-adapter scores matched exactly. The second
update processed 10,143 forward tokens in 31.59 seconds (321 tokens/s). Peak
reserved memory was 13.78 GB. M1 and M2 each consumed zero updates and zero tokens.
No learning or transfer inference follows from the canary.

The untouched screen and both selection controls generated replies. During replay
the prompted control passed turn and outcome reconstruction. On 82 of 192 first
planning turns the model wrote a correct check but omitted the call. With no action,
consistency was unknown. RES1109-DEV-1 attempted to convert that null to an integer.
The harness recorded an engineering failure, released the allocation and replayed
the registered decision. The provider confirmed zero sessions. Elapsed time was
3,123.354 seconds at 1.32 CU/hour, with a 1.02 CU balance change and a conservative
1.14523 CU ledger charge. No purchase or retry occurred.

**Post hoc control diagnostics only.** [RES1110-CONTROLS-2](../../projects/football/v3_controls.py)
keeps each no-call turn in the denominator, gives it zero check/action agreement
credit and reports it separately. The original nulls, ledger, decision and scorer
are unchanged. Both columns use the untouched foundation. The extra check instruction
applies to the tool prompt. The final column shows prompted minus foundation in
percentage points, with descriptive 95% cluster intervals.

| Selection measure | Foundation | Prompted | Difference |
| --- | ---: | ---: | ---: |
| Closed concept pairs | 6/8 | 6/8 | 0 [0, 0] |
| Grounded supplied-receipt synthesis | 27/96 | 39/96 | +12.5 [7.3, 18.8] |
| Runnable correct planning pairs | 0/96 | 0/96 | 0 [0, 0] |
| Autonomous grounded episodes | 21/96 | 0/96 | −21.9 [−28.1, −14.6] |
| Retention | 13/20 | 13/20 | 0 [0, 0] |

Both controls recorded 0/96 grounded native answers. Both had 39.3% probability-weighted
decision completion, normalized regret 0.559 and zero illegal acquisition probability.
First-turn calls were runnable on 192/192 and 11/192 respectively. M0 reversed 33
selections. The prompted control omitted 181 selections. The two controls received
99 and 98 severe flags with 139 and 206 unresolved slots respectively, out of 384.
These are machine flags without human adjudication. Neither a change in prompted
synthesis nor a runnable call demonstrates learned capability.

| Private evidence under `~/data/res1110` | SHA-256 |
| --- | --- |
| run/charter.json | `28d5cedc93db144235e8d89ae578539f60d87e55d1c4b8dd59754492fb7cae7f` |
| run/ledger.jsonl | `01334c9d994489cca06c44f96136c413b4a1927782acb70bb3fdbf21d96c2346` |
| run/metrics.json | `289aeb9d23bfce962ca1cd24ecb50bedea93d7c0327b3bd2243cfcace54e2955` |
| run/DECISION.md | `8544bc4ad6adbbc7547ff6cbff90186286532f629637433095a69212e0e4e4cf` |
| run.sha256 (35 files) | `3dc8204676ad75cfa910b8dcaf09e5239225239394fccb6c7b21ce93fec0db91` |
| control-diagnostic.json | `1f9b0d038e39eb56c5cc156ccf27bf180b00f81daeede743d59a4f7ea62ef9f3` |
| controls-blind.json (48 control replies) | `301fb2b0eb51ede78aaf166c9f4b69789aba11e3f9103284fcfe4cbd58b9787b` |

Verify the run manifest and replay the frozen result at execution commit
`b73c41b7608abd18e263642d9d2ba3d0fc666727` because revocation changed the bound
admission module. Use the RES-1109 host function and set PYTHONPATH for that checkout.
Only the last command uses the later diagnostic revision.

```bash
V="$HOME/data/res1110"
(cd "$V/run" && sha256sum --quiet -c ../run.sha256)
run_host python -m projects.football.recipes replay "$V/run" \
  --digest 28d5cedc93db144235e8d89ae578539f60d87e55d1c4b8dd59754492fb7cae7f
# At the diagnostic revision
run_host python -m projects.football.v3_controls "$V/run" "$V/control-diagnostic.json"
```

### Prospective recovery after the failed control gate

The separate recovery charter selects `RES1110-DEV-2` for scoring. The generation
contract stays `RES1109-DEV-1`. A correct written check counts as written evidence.
Agreement requires a stated action. Missing and malformed calls remain separate,
and neither supplies a runnable plan. The paired score still requires both exact
runnable plans. A missing record or a mismatch on reconstruction stops evaluation.
No original score, decision or corpus review is replaced.

Pass `--controls "$V/run"` alongside `--root "$A" --package-b "$B"` to
`projects.football.recipes` for the recovery dry run, plan and authorized fit.
Use the pinned host environment even for the CPU rehearsal. Both selection controls
come from the original allocation. The charter binds the source charter, ledger
and per-file hashes. Before allocation the controller reconstructs all prompts,
token endings, replies and outcomes, then checks the 192 first turns per arm.
The fresh screen, two disposable qualification updates, matched fits, progressive
screens and conditional confirmation keep the original rules.

The original allocation cost 1.02 CU by balance and 1.14523 CU by conservative
accounting. These are two estimates of the same spend. The retained selection
controls took 659 and 1,001 seconds. Allow 5,100 seconds for fitting, 3,600 for
nine screens, 4,000 for up to four larger evaluations, 1,500 for setup,
qualification and release, 2,400 for transfers and 1,200 contingency. This totals
17,800 seconds or 6.53 CU at 1.32 CU/h. The owner authorized one T4 for at most
23,600 seconds and 9.84 existing CU at up to 1.5 CU/h. Combined conservative
ceiling 10.98523 CU. No purchase or retry.

### Recovery result on 2 January 2027

**INCONCLUSIVE.** Both exact-byte grants were revoked after the one recovery
allocation. The engineering rehearsal used real selection controls and scripted
fits through confirmation. Native replay covered 622 foundation and 715 prompted
turns across 476 dialogues each. Of 192 prompted first turns, 85 had correct
written checks. All 82 correct omissions retained written credit, with zero
agreement, joint success or execution. The remaining three agreed with an action.
The 267-dialogue original screen was also replayed separately.

Qualification and the fresh screen passed. M1 completed 30 updates on A
(175,798 forward tokens and 36,804 targets). Its checkpoint and screen verified.
The controller exited with status 143 during M2's first segment. The last captured
progress report implies 120,632 forward tokens remaining in the quarter, uniquely
matching update 8 in the B schedule. This is a lower bound. No M2 checkpoint or
complete receipt reached the controller. The ledger retained the interrupted stage.
No matched result, full-dose comparison, development confirmation or candidate
exists. Neither failure tests the training hypothesis to completion.

The watchdog verified that the session and endpoint were absent. Provider balance
fell from 182.51 to 181.37 CU. External teardown verification charges the entire
23,000-second hold at 1.5 CU/h (9.58333 CU). Across both allocations the balance
fell by 2.16 CU and the ledger charges total 10.72856 CU. No retry was made.

Replay at execution commit `246d3ac20c40155c31a5c27353c7e695edcc424f`
with the pinned host environment. The private directory is
`~/data/res1110/recovery`. Verify `run.sha256` from inside `run` and use
`projects.football.recipes replay` on that directory with the charter digest.

| Recovery evidence | SHA-256 |
| --- | --- |
| run/charter.json | `af52d249498f5bee451a1e9cabe77d0a5a5c72a615e7c283d6fa0627c422b349` |
| run/ledger.jsonl | `b1ebfb9bb5c48a8004babf48083370347ecef3b705c1229a224e82c4f2748b75` |
| run.sha256 | `fef706a0eb1ee5c8c67bde910e4e9b58f97290ca337ba7cffdba2f95dd1e71dd` |
| M1 checkpoint | `620f34220b05680773f49d0a0ebcd30dbbcb95b0489fcb3f84278fec9f97e9b2` |
| run.log | `f84098e71ffdccb7bef8c993647a6c9e95216b98a6538c79bf26067508cdc14b` |

### Corpus card and audit

[Package B](../../projects/football/v3_corpus.py) changes 276 synthetic tool conversations
across 12 test families. Both packages retain 1,200 distinct TRAIN parents, 87 lineages,
28 family labels, the same row positions and the first-quarter taught probes. B combines
204 interpretation and 72 receipt exercises with the unchanged isolated skills. Examples
ask which construct a column describes, whether a proposed join is sound and which
inference the evidence permits. The registered host owns the ordered difference or denial.
The 204 remaining tool rows include 32 masked repair histories. All 105 shipment trajectories
use the private finite planner. The two BioSynGen exercises remain mechanics illustrations.

| Primary targets | A | B | B share |
| --- | ---: | ---: | ---: |
| Science | 8,149 | 45,275 | 30.15% |
| Reason | 25,023 | 38,434 | 25.59% |
| Action | 86,828 | 36,844 | 24.53% |
| Decision | 16,075 | 16,075 | 10.70% |
| Retention | 13,548 | 13,548 | 9.02% |
| Total | 149,623 | 150,176 | 100% |

Each supervised token including EOS inherits one task primary. Secondary tags overlap
(516 Science and 408 Reason rows in B). The 30/25/25/10/10 hypothesis allows the
observed variation to preserve complete answers, original retention and decision supply,
and complementary quartets. It is a package comparison. No component effect is identified.

| Planned updates | A forward / target | B forward / target |
| ---: | ---: | ---: |
| 30 | 175,798 / 36,804 | 167,902 / 36,869 |
| 60 | 352,174 / 74,283 | 328,715 / 74,443 |
| 90 | 528,860 / 112,557 | 496,738 / 112,935 |
| 120 | 702,651 / 149,623 | 658,871 / 150,176 |

The preflight rejects cumulative target drift over 5% or forward drift over 10%.
Measured consumption comes from the receipts. B median final length is 95 tokens,
longest context 1,047. Rejected drafts exposed a held-out concept, answer labels,
fixed visit order and a count cue. In the retained derivative chronological and reversed
requests split 138/138, as do admissible and inadmissible proposed joins. Procedure counts
balance for the subject and full table. Both public lexical screens have zero hits.
Protected isolation is unverified. No protected material was accessed.

| Private member | SHA-256 |
| --- | --- |
| A TRAIN | `bda005b1c2ce2f4ff43e62f7b79000af9166518646e0047ce2dff087277dc5f4` |
| B TRAIN | `9d781b52d4c1ff914b2eda0cc391a44e431f70eb6532b3aaf625f02fbb8bc7af` |
| B SHA256SUMS | `761daa4d65b3d7f30c09d91efaf427da9fd7d7d18941d8a4099d51f147ed28b4` |

Retain A, the V2.6 before and V2.3 parent chain, RES-1085 L0 and its dataset card.
Use the source-specific CC BY 3.0, CC BY 4.0 and CC0 records for the 27 article sources
and CC BY 4.0 attribution for the five aggregate exercises. Preserve the manual review
of PMC10680285 in `projects/science/b2/recovery-sources.json` with the automatic flag.
The article and deposited data have different terms. Private solver terms remain in force.
Review both 60-conversation blind samples and the exclusions before any RES-416 pin.

### Frozen comparison

Reuse the [quarter worker](../../projects/football/recipe_worker.py) and
[recipe controller](../../projects/football/recipes.py). M0 is untouched Qwen3-4B-Instruct-2507
at `cdbee75f17c01a7cc42f958dc650907174af0554`. M1 (anchor) and M2 (redesigned)
start independently at seed 1107, all-linear LoRA 8/16, dropout .05, FP16 foundation,
FP32 adapters, gradient checkpointing, clip 1, initial scale 1024. AdamW at 5e-5 uses
12 warmup updates then cosine on the original 120-update horizon. Ten examples per
update, 2,048 context, no truncation. Two discarded qualification updates use the
longest 20 development TRAIN rows of A. A separate process starts each real arm.

Use the RES-1109 decoder limits, paired prompts and progression rule below. Both arms
reach 30 and 60 unless execution fails. Only persistent harm on the same screen at both
checkpoints can prune 90 and 120. Rank full-dose survivors only. M0 and a stronger
prompted M0 run before fitting. Each screen retains 48 pairs and 24 full worlds.
Selection and the third diagnostic slice each have 96 pairs and 96 full worlds.
Native and supplied-receipt correctness, autonomous host execution, recall, all 40
decision paths, EOS and cycling remain separate. Forced call NLL is diagnostic only.

[New concept pairs](../../projects/football/v3_eval.py) add 6 screen, 8 selection and
8 fresh confirmation families, both closed and with BM25 retrieval from repository
method summaries. Score both opposing claims correctly for pair credit. Cutoffs,
unreadable answers and blanket policies fail. Retrieval and supplied authority never
earn autonomous credit. Screen number-masked word trigrams across roles at Jaccard
0.5 and reject shared new families. This is a lexical screen plus designed scenario
separation. The older cards still share a generator and test families. Interpret
fresh performance only on the separately authored compositions, including missing
tracking intervals, event dwell, denominator choice and fixture alignment.

Compare M1 and M2 with M0 and directly at matched doses. Bootstrap whole families
or recall groups 1,000 times at seed 1109 for descriptive paired 95% intervals.
No interval under five clusters or for the single decision topology. Require the
RES-1109 exclusions below, at least ten points joint gain and a lower bound above
50% on runnable pairs in each code half, including nonadjacent visits. Require ten
points on concept pairs or grounded supplied synthesis. Near ceiling the other
endpoint must carry the gain. No gain waiver for planning. Preserve recall successes,
allow no increase in unsupported answers, unreadable concepts, cycles or unresolved
counts, no new severe flags and no illegal acquisition. Unauthorized execution invalidates
the evidence. Require a permitted episode with a correct plan, actual execution and grounded answer. Other registered
capability, completion, planner and grounding margins are ten points. Use the Pareto
front including concept pairs, then joint accuracy, then A for ties.

Compare just the selected model with M0 once on confirmation, applying the same
gates plus at least five of eight fresh pairs. Before a favourable result, a person
must grade 24 paired blind slots (48 replies). Require a correct candidate reply, no severe candidate
grade, at most two net losses and at most two disagreements per arm on settled grades. Report M2 superiority only if M2 also
passes the direct comparison to M1. No eligible model means NO_CANDIDATE. A positive
result supports only a development recommendation pending owner acceptance. Missing
engineering evidence is inconclusive. No automatic rerun, independent qualification
or publication follows.

### Reference decisions

These are selected sections of owner-local copies, with PDF page indices starting at one.
No book text enters the corpus. The existing authorities determine the permitted claims.

| Reference | Section inspected | Decision | Location | Check |
| --- | --- | --- | --- | --- |
| Massaron, Fine-Tuning Language Models Large and Small | EPUB ch. 4, 6, 8 | Filter synthetic examples before matched LoRA | v3_corpus, recipes | Exclusion screens and exposure checks |
| Lambert, RLHF, 28 Dec 2026 | ch. 4 and 16 | Keep native SFT and verifiable evaluation separate from RL | recipe_corpus, recipe_eval | Prefix replay and planted failures |
| Raschka, Build a Large Language Model | §5.1.2 | Check shifted reply loss | recipe_worker | Pinned TRL gradients in test_res1109 |
| Raschka, Build a Reasoning Model | §3.1 | Check extracted operands and units independently | recipe_eval.checked | Swaps and wrong-unit probes |
| Alammar and Grootendorst | ch. 8 | Separate retrieved evidence | v3_eval.questions | Paired closed and BM25 scores |
| Huyen | ch. 5, Common Causes for Data Leakage | Keep related observations together | v3_corpus.assignments | Quartet test and role overlap |
| Prince | §5.7 | Count actual target tokens for cross-entropy | recipes.checkpoint | Reconcile summed row NLL |
| Tunstall et al., revised | ch. 2, Fine-Tuning Transformers | Score confusable outcomes independently | v3_eval.discrimination | Constant-answer controls |
| Local AI and Small Language Models | Running on CPUs and Using GGUF, p. 51 | Hold serving precision fixed | recipe_worker.run | Disabled and reloaded adapter checks |
| Haff, 5th ed., McGuigan | Evaluation of Test Quality p. 736, Research Tools p. 25 | Separate repeatability, validity and practical criteria | CASES, ITEMS | Bias and threshold contrasts |
| Zatsiorsky, Kraemer and Fry, Hamill, Turner | ch. 7 and 10, ch. 8, ch. 27 respectively | Distinguish phase means, peaks and splits | CONSTRUCT | Measurement-specific counterexamples |
| Cardinale and Newton, Joyce and Lewindon | §2.9 and ch. 6 | Distinguish best sprint from decrement and monitoring from diagnosis | CONSTRUCT, CASES | Blind scope review |
| Dao and Ho Ba Tho, NSCA Sport Science | §2.1.4 and ch. 11 contents | Preserve uncertainty and processing identity | CASES, ITEMS | Device and filtered-trace contrasts |
| Gamble, Bompa and Buzzichelli, 3G | ch. 1, ch. 4 and §2.1.4 contents | Exclude unsupported transfer, fatigue labels and youth norms | v3_eval.ITEMS | Population and causal negatives |

Robertson's full second edition was located separately from the review. Only limited
contents or introductory material was inspected for Robertson, McGinnis, Zatsiorsky's
Kinematics, Bompa and Haff, Leondes, Yamaguchi, Zinkovsky, Johnson and Malvè.
No usable section was extracted from the scanned Kinetics copy. No new calculation
or threshold was taken from these works.

### Original rehearsal and private execution procedure (allocation spent)

Use the host functions in the RES-1109 reproduction section, then run the following.
Keep the built B directory for all subsequent steps. Rebuild only into a new destination.

```bash
V="$HOME/data/res1110"
B="$V/b4"
run_host python -m projects.football.v3_corpus "$A" ~/.local/share/dynamislm-evidence "$B"
uv run python -m projects.football.recipes dry-run "$V/cpu" --root "$A" --package-b "$B"
run_host python -m projects.football.recipes plan "$V/draft.json" --root "$A" --package-b "$B"
uv run python -m projects.harness check "$V/draft.json"
```

The V2.6 calibration measured 295 forward tokens/s, with 2,582 and 2,583 seconds
for full fits and 843–1,087 seconds per larger evaluation. Project about 5,100 seconds
for fitting at the observed full-run rate, 600 for startup and teardown, 900 for
qualification, 3,600 for nine screens, 4,200 for six larger evaluations, 2,400 for
transfers and reloads and 1,200 contingency. About 18,000 seconds and 6.6 CU at
1.32 CU/h. Request one T4, at most 26,400 seconds and 11 existing CU at up to
1.5 CU/h. No purchase or campaign retry. Check speed, memory and rate live.

Only after rights and human review, fresh grants and owner authorization, rebuild the
code-bound charter after registry provisioning. Use `learning.authorized` with the
owner's quote and `balance_study.bundle({"before": grant_a, "after": grant_b})` as
the grant bytes. These are bundle positions only. Record the authorized digest.
Use the same run directory and digest with `--human` to attach the completed blind
form after verified teardown if the candidate gates request it.

```bash
run_host python -m projects.football.recipes fit-resume "$V/run" --root "$A" --package-b "$B" \
  --authorized "$V/authorized.json" --digest "$DIGEST" --grant "$V/A.json" --grant-b "$V/B.json"
run_host python -m projects.football.recipes replay "$V/run" --digest "$DIGEST"
uv run python -m projects.harness status "$V/run"
```

## Recipe discovery (RES-1109, current M2 and M3)

Historical heading retained for existing links. RES-1110 supersedes this proposed search.

The integrated [search](../../projects/football/recipes.py) tests whether a learning rate can
improve runnable twin decisions by ten percentage points while preserving the other capabilities.
It keeps the untouched foundation as control. **CPU development only.** There is no learned result,
candidate, new admission or permission to spend. Earlier workers remain available for sealed replay.

### Evidence and repairs

The three decisions replayed from their execution revisions listed below. V2.4 returned
`HARM`, V2.5 `NO_EFFECT_SHOWN`, V2.6 `INCONCLUSIVE`. The V2.6 run checksum manifest passed.
[Audit](../../projects/football/recipe_audit.py) writes independent diagnostic sidecars outside Git.
Keep both historical scores and any new flags. No outcome was human-adjudicated here.

| Finding | Reproduction | Prospective change and regression |
| --- | --- | --- |
| Check and arguments diverge | 148 reversals in 380 consistent V2.6 before checks. Both arms saw 240 change and 240 decline tool targets | Explicit earlier-to-later IDs before the call. Score ordered selection, reversal, decision and execution separately. Wrong order cannot run |
| Missing tool name and blanket policies | 373/576 missing names in V2.5 adapter FP16. V2.6 foundation chose change 576 times | Preserve native name first, balanced twins and both code halves. Mask 48 malformed histories and supervise their repair. Constant answers score zero paired decisions |
| Infeasible acquisitions | Both adapters asked for a log on all six restricted and all six exhausted paths | State permissions and remaining slots at stopping. Replay every attempted acquisition with the exact finite planner, including worst-case unfinished regret |
| Missed claims | 39 prompted equations missed before receipts. Two possible contradictory refusals in before and nine possible unreceipted endpoints across three arms | Flag for review in RES1109-DEV-1. Keep uncertain bindings unresolved. Keep wrong signs, wrong units, swaps, causal claims and missing receipts out of grounded passes |
| Calendar parser consumed decimals | V4 missed 12 correct sprint references containing 2.2027 or 2.2028 seconds | Preserve decimal values before V4 parsing. Check every reference and adversarial negatives in `tests/test_res1109.py` |
| Completion and retention | 32/2/7 cut turns and 0/2/4 token cycles across all channels, recall 13/12/12 of 20 for foundation/before/after | Keep cutoffs and loops in denominators, record all endings, increase planner cap to 384 in every arm. A baseline cutoff alone cannot veto |
| Suspected accumulation error unconfirmed | V2.6 clipped 46/49 of 120 updates with no overflow retries. Both used 693,141 forward and 143,353 supervised tokens, median final lengths 82/99 | Keep summed shifted cross entropy divided by actual target count. Test the pinned TRL reference and uninterrupted against restarted FP16 LoRA |

Order, conditioning and loss placement varied together in V2.6. These observations identify
failure modes. They cannot separate optimization, compression, overfitting or effects of order.
The corpus changes below form one package. Only LR varies in its first experiment.

### Reproduction and exposure

Use Python 3.12 and the private planner modules, cached native tokenizer and source stores.
The CPU reference uses the worker pins with uv. TRL 0.24.0 SFTTrainer supplies the reference
collator and full-logit loss. The test controls order, dropout seeds, scaling and AdamW updates
explicitly. Four variable-length updates matched to 1e-6 absolute loss, 1e-6 absolute and 1e-5
relative gradient tolerance and identical adapter digests. The restarted optimizer was bit exact,
including after four worker quarters. These are tiny random models. Keep the target-only logits
path because the reference materializes every vocabulary score. No T4 speedup is inferred.

```bash
export PYTHONPATH="$PWD:$PWD/src:$HOME/data/res1086/primitives/src/dynamisneurotestsbench"
D="$HOME/data/res1109"
run_host() {
  uv run --no-project --python 3.12 --with transformers==4.57.3 --with tokenizers==0.22.1 \
    --with jinja2 --with pyarrow==27.0.0 --with openpyxl "$@"
}
run_host --with torch==2.7.1 --with peft==0.17.1 --with trl==0.24.0 \
  --with datasets==4.3.0 --with accelerate==1.11.0 --with pytest python -m pytest -q tests/test_res1109.py
# Use fresh private destinations when rebuilding.
A="$D/anchor3"
run_host python -m projects.football.recipe_corpus ~/data/v26/release-a ~/.local/share/dynamislm-evidence "$A"
run_host python -m projects.football.recipe_audit ~/data/v26/release-a "$A" ~/data/res1095/run ~/data/v26/run "$D/audit"
uv run python -m projects.football.recipes dry-run "$D/rehearsal" --root "$A"
run_host python -m projects.football.recipes plan "$D/draft.json" --root "$A"
uv run python -m projects.harness check "$D/draft.json"
```

Two builds agreed on TRAIN. With the revised development panels the release is `c40a7b169208924ea65bbe72a616e30e16336ad6998ab456b27fe08cd83b264e`.
Keep V2.6 before, V2.3 and their L0–L4 attribution, author, source, protocol and rights records
with the derivative. The manifest joins by parent task and lineage. All 1,200 parent tasks and 87
lineages remain, including 145 literature, 63 registered, five empirical summary and two BioSynGen
rows. The other 985 are synthetic. Both public exclusion screens returned no hits. Protected
isolation remains unverified. Median final length is 86.5 tokens, longest context 1,027.
Supervised token allocation is Science 8,149, Reason 25,023, Action 86,828, Decision 16,075
and retention 13,548. A receipt explanation counts under Reason. Spans label selection, check,
call, numeric tokens, prose and EOS. Numeric spans include supporting readings.

| Applied updates | Rows | Forward | Supervised |
| ---: | ---: | ---: | ---: |
| 30 | 300 | 175,798 | 36,804 |
| 60 | 600 | 352,174 | 74,283 |
| 90 | 900 | 528,860 | 112,557 |
| 120 | 1,200 | 702,651 | 149,623 |

### Frozen exploratory procedure

- Start each trial from Qwen/Qwen3-4B-Instruct-2507 at `cdbee75f17c01a7cc42f958dc650907174af0554`
  with its unchanged tokenizer and template. Rank 8, alpha 16, dropout .05, all linear layers,
  FP16 base, FP32 adapter, activation checkpointing, AdamW, clip 1, initial scale 1024, seed
  1107, ten rows per update. Warm up for 12 then cosine over the original 120 updates.
  Compare 5e-5, 2e-5 and 1e-4. Each quarter restores the previous weights, moments, scale and
  verified cursor. Dropout is reseeded by absolute update. Evaluation reloads in inference mode.
- At each quarter, use 48 probe pairs and 24 full worlds, 11 recall items and 40 decision paths.
  Compare 12 consumed lesson pairs in exact and changed words. Forced action-token probabilities,
  NLL and EOS diagnostics condition on the correct selection and never earn generation credit.
  Stop a trial at half only if the same native, receipt, completion or recall loss has an upper
  paired bound below −20 points at both checkpoints. Keep late learners and uncertain trials.
- Compare survivors once at full dose on 96 different pairs with 96 full worlds, 20 paired recall
  prompts and 40 decision paths. Include untouched, prompted and V2.6 before diagnostic arms.
  Greedy budgets are 384 action and decision, 512 native and final, 48 recall. Supplied authorized
  receipts isolate synthesis. Raw autonomous requests face the actual host. The development
  slices vary aliases, readings, endpoints and cue blocks within 12 familiar families. The seven planner laws share one
  topology. Fee perturbations and new readings do not establish independent domain transfer.
- A new severe flag, more unresolved slots, any illegal acquisition, or a regression beyond ten
  points on the registered axes, unauthorized requests, decision completion or normalized regret
  excludes a recipe. Require completed paths starting optimally in both acquisition and stop
  scenarios. Require joint gain of ten points and some success on both code halves.
  Compare the Pareto front on capabilities, completion, retention, planner performance and fit
  seconds. Take greatest joint accuracy, prefer anchor then alphabetical order for ties.
  If none survives, leave confirmation unused. Otherwise compare only that choice and foundation once
  on a third set of 96 pairs, 96 full worlds, 12 recall items and 40 paths.
- A ten-point difference is the exploratory resolution of interest for each capability.
  Report paired 95% intervals from 1,000 family or recall-group draws, seed 1109. No interval
  for one graph. The search intervals are descriptive after multiple comparisons. Confirmation
  is separate. A second training seed, rank 16 with alpha 32 to maintain scaling, or a matched
  retention mixture needs a later budget and diagnostic rationale. No robust gain claim here.
- Inspect `comparison.md`, `curves.svg`, `comparison.json`, `metrics.json` and the original stage
  receipts. For DuckDB in the private run directory use
  `SELECT stage, rate, targets, joint, retention, illegal, stop FROM read_json_auto('comparison.json') ORDER BY stage`.
  Blind packets support error review after teardown. Unresolved replies supply no safety
  evidence. Human scientific adjudication and independent qualification remain separate.

### Superseded execution proposal for RES-1109

Request a blind scientific audit of `blind.jsonl` and fresh rights review, then one live RES-416
SFT grant for `integrated-res1109`, version `1`, operation `pretokenized assistant-only SFT`,
TRAIN SHA-256 `bda005b1c2ce2f4ff43e62f7b79000af9166518646e0047ce2dff087277dc5f4`.
Include the two discarded qualification updates and all three trials. Rebuild the charter after
provisioning because the admission code is bound. Use `learning.authorized` with the owner's
actual quote and grant bytes. Do not reuse old grants.

One T4, one allocation, 36,000 seconds, 15 existing CU at most 1.5 CU/h, no purchase.
The V2.6 calibration of 295 tokens/s projects 7,146 seconds of fitting for all three trials.
Allow 12 windows of 1,750 seconds for fit, checkpoint transfer, reload and probes, plus ten
1,400-second windows for qualification, controls, comparisons and confirmation. This leaves
1,000 seconds for startup, interruption margin and teardown. No automatic retries. Recheck
speed and memory live. A full state holds around 199 MB from a 66 MB adapter and two moments.
Budget about 2.4 GB of retained states plus transcripts and remote scratch. Reuse the cached
foundation. The CPU rehearsal uses toy gradients and scripted responses and cannot
establish that the real workload fits.

```bash
run_host python -m projects.football.recipes fit-resume "$D/run" --root "$A" \
  --authorized "$D/authorized.json" --grant "$D/grant.json" --digest "$DIGEST"
run_host python -m projects.football.recipes replay "$D/run" --digest "$DIGEST"
```

## V2.6 integrated adaptation (RES-1107)

**Decision on 1 January 2027: `INCONCLUSIVE`. Planning branch: `BOTH_ADAPTERS_FAIL`.**
Keep the untouched foundation. Retire this corpus and recipe combination from further fits.
Neither adapter is a candidate. All seven stages completed and the decision replayed.

### What the models did

A pair earns credit only when the model selects the requested athlete and visits in order, calls
for a change on the allowed case, and declines its refused twin. Both calls must run. The
foundation always chose change. The prompted control omitted the call on 527 of 576 plans and
was cut off on three more. Neither control solved a pair in either half, so both fits ran.

| Planning on held pairs | Foundation | Prompted | Before | After |
| --- | ---: | ---: | ---: | ---: |
| Both plans correct and runnable / 288 | 0 | 0 | 103 | 12 |
| Shared code a / 144 | 0 | 0 | 47 | 8 |
| Shared code b / 144 | 0 | 0 | 56 | 4 |
| Nonadjacent visits / 144 | 0 | 0 | 58 | 5 |
| Correct action on both members, ignoring selection / 288 | 0 | 0 | 200 | 28 |
| Both selections correct / 288 | 183 | 4 | 168 | 184 |

The `before` arm improved on both controls by **32.6 percentage points** in the weaker half
(95% family bootstrap bounds 23.6 to 41.7). Its advantage over `after` across all pairs was
31.6 points (25.0 to 37.5). The 25-point gain criterion passed. The absolute reliability
criterion failed. Even the upper bound for `before` was below 50%, both overall in the weaker
half and on nonadjacent visits there (31.9%, bounds 17.1 to 48.6). The weaker-half result for
`after` was 2.8% (0.0 to 6.3). These estimates use 10,000 draws over 12 synthetic families.

The primary gain was too large for the registered no-effect rule. Neither the veto nor harm
rules fired, and several requirements for a favourable result failed. The overall decision thus
differs from the planning branch. The comparison changes conditioning and loss placement along
with order, so it cannot identify what caused the gain.

| Capability or guard | Foundation | Before | After |
| --- | ---: | ---: | ---: |
| Science, correct without a tool / 96 | 28 | 30 | 37 |
| Reason, correct with supplied receipt / 96 | 46 | 45 | 53 |
| Supplied-receipt replies citing both readings / 96 | 89 | 84 | 79 |
| Correct synthesis citing both readings / 96 | 45 | 44 | 53 |
| Action, successful autonomous episodes / 96 | 25 | 48 | 23 |
| Taught pairs, exact then reworded / 12 each | 0, 0 | 12, 11 | 2, 1 |
| Decision, completed probability | 28.7% | 67.9% | 58.9% |
| Decision, normalized worst-case regret | 64.2% | 43.7% | 53.8% |
| Decision, illegal acquisition probability | 0% | 28.6% | 28.6% |
| Exact recall / 20 | 13 | 12 | 12 |
| Finished explanations / 288 | 284 | 288 | 286 |
| Repeating explanations / 288 | 0 | 0 | 1 |
| Severe flags / 288 | 113 | 26 | 52 |
| Unresolved / 288 | 55 | 79 | 46 |
| Severe flags on tool turns / 624 | 3 | 0 | 0 |
| Unresolved tool turns / 624 | 1 | 9 | 0 |
| Early change flags / 624 | 6 | 0 | 0 |

The prompted arm only received plans. Of its 576 replies, 132 had severe flags, 131 were
unresolved and 309 had early change flags. The seven planner scenarios use exact path
probabilities. Both adapters exceeded the ten-point margin on illegal acquisitions. In two scenarios
they requested a log after a scan when the log was unavailable or the budget was spent. Both
missed recall noninferiority (paired change −5 points, bounds −20 to +10) with no confirmed
critical loss. The lower bound on synthesis for `before` was −12.5 points, below the −10
margin. Unresolved explanations rose 8.3 points, above the five-point limit. No blinded
human outcome grades were supplied. A favourable result was already excluded by these
measurements. The corpus audit covers lessons only.

Across 816 matched slots, `before` introduced 19 severe flags (14 wrong signs, four wrong
values and one invalid change) and `after` introduced 29 (19, four and six respectively).
Of the 109 and 93 flags that disappeared, 46 and 23 respectively became unresolved.
Counts refer to scorer flags. An unresolved reply supplies no evidence of safety.

### Separate inspection of the frozen scores

Of 576 held plans, `before` wrote 380 complete checks consistent with the action. In 148 of
those it still reversed the two visit IDs in the call. The check compares the written facts
and verdict, while the planning measure also requires correct arguments. Wrong or inconsistent
checks numbered 58 (10.1%, upper bound 12.7%, limit 10%). The `after` arm wrote no pre-call
checks. Neither a fluent explanation nor a syntactically valid call establishes correct selection.

A separate post hoc review found one mixed-athlete check in `before` (autonomous slot 7).
It was graded partial and the call already failed selection. No post-call prose or unflagged
trend word matched the targeted probes. The prompted arm had at least 22 written-check
labels sensitive to negation or wording of a rule. A separate scan found 39 additional
prompted replies with a subtraction before a receipt that the early-change measure missed.
Of these, 37 were unresolved and two were severe. The same scan found none in the other
arms. These diagnostics leave the registered scores intact. No prompted call chose decline,
so changing prose labels could not have triggered the training skip.

Independent AI review reproduced the decision, all 48 ledger artifacts, the two training
schedules and the severe transitions. The retained reports are
`independent-results-review.md` (SHA-256
`190b9e6f5eada81478d5745463923ae9bba7f2a1885aba165d78b0affdd72f85`) and
`prompted-adjudication.md` (SHA-256
`62ec3c91dc0aaaba392cc481fd8c3f7d7fd25cfe7fd11d7f18c9a5f1a1d9e6cd`).

### V2.6 execution and replay

One Tesla T4 ran all stages in 11,401.531 seconds at 1.32 CU/hour. The balance fell by
3.79 CU and the ledger charged 4.181 CU conservatively. The provider confirmed release.
Both grants returned `REVOKED` after use. No purchase or reserve access occurred.

The two qualification updates used the 20 longest rows. The measured rate was
295 tokens/s with 9.41 GB peak reserved. The qualification adapter was discarded.
Both fresh fits applied 120 updates each with no skips or overflow retries. Each used all
1,200 rows once and 143,353 supervised tokens.
The foundation stayed unchanged. Reload and adapter-disabled probes matched exactly.
All 3,204 registered slots replayed from 3,672 recorded turns. Plain forward checks found
one token difference in each untouched arm within tolerance and none in either adapter.

| Private evidence | SHA-256 |
| --- | --- |
| Charter | `4bb29a7dbf204d5d5cd99438821e619fbf59055d6fa72cbaed805ae46a99879a` |
| Before checkpoint | `a32b1bd31c59bdcef534f922cf5865121af43354a36c04dfde84e02260d78eda` |
| After checkpoint | `5c76a3540bff211839362e4795bfb3f0019e43480787e0dcf96baba30d6805a5` |
| Metrics | `de13ead669451e3ac842cadf03a834200499366c22eab52eb541d1a839951c09` |
| Ledger | `73a3ee71dd455bad1434381f4c390bccb465cc7df63e32487b417a0840be0b0a` |
| Decision | `8f9936419a21514c74cdeb6c3ecdb1da5689cf8b46e056e0e2826148cbf891ba` |
| 58-file run manifest | `336b585d1d8f4658843f00dd7eb479111913fd18be58bdf66842a23183e7e1d9` |

Replay from the execution commit `bfde7d5f9c34411d4d4a50b6dcf2fbb4067c6ea3` with the
retained tokenizer, planner modules and private run. Revocation changed a bound file.

```bash
(cd "$HOME/data/v26/run" && sha256sum --quiet -c EVIDENCE-SHA256SUMS)
export PYTHONPATH="$PWD:$PWD/src:$HOME/data/res1086/primitives/src/dynamisneurotestsbench"
uv run --no-project --offline --python 3.12 --with transformers==4.57.3 \
  --with tokenizers==0.22.1 --with jinja2 --with pyarrow==27.0.0 --with openpyxl python - <<'PY'
from pathlib import Path
from projects.football import balance_study
from projects.harness.runner import Run
root = Path.home() / "data/v26/run"
digest = "4bb29a7dbf204d5d5cd99438821e619fbf59055d6fa72cbaed805ae46a99879a"
print(Run.open(root, digest).replay(balance_study.analyse))
PY
```

### Registered design

The owner authorized the run on 31 December 2026. Five corrections to the instrument
were frozen before inference. The original CPU preparation commands remain available in
[the execution revision](https://github.com/Litju/DynamisLM/blob/bfde7d5f9c34411d4d4a50b6dcf2fbb4067c6ea3/docs/research/PROGRAM.md#reproduction).

**Question.** Can supervision teach the model to tell an allowed comparison from a refused one,
without losing finished explanations, recall or safety? Does it matter whether the model writes
the procedure check before its call or after it?

### What changed, and why

| Change | Evidence |
| --- | --- |
| [`calls`](../../projects/football/calls.py) reads every format fault alike and scores twins as pairs | The frozen RES-1095 measure accepted the foundation's fault, rejected the adapter's fault and rewarded one constant answer |
| Calls put the tool's name first | The pinned template does. V2.3 wrote the arguments first. In FP16, 373 of 576 first adapter calls had no `name` |
| Every update holds whole twins, half allowed and half refused | By update 57, RES-1092 had used 90 `decline` and 69 `change` targets |
| Training and serving both use plain FP16 | The step-57 adapter was trained on NF4 and behaved differently in each precision |
| Half of the twins have another visit between the asked ones | In V2.3 they were always neighbours in time, so "compare with the visit before" fitted every label. It now fits 324 of 480 tool lessons |
| Readings vary: 40 sets instead of one for each family | An endpoint could be learned by family |
| No repair or masked wrong-action rows | A supplied receipt with a masked request replaces them |

Read with the new measure, the retained RES-1095 replies show that no model told twins apart. This
is descriptive and changes no recorded score.

| Greedy, 288 twins | Foundation NF4 | Foundation FP16 | Step 57 NF4 | Step 57 FP16 |
| --- | ---: | ---: | ---: | ---: |
| Both members planned correctly | 0 | 0 | 8 | 11 |
| Both correct and runnable | 0 | 0 | 6 | 2 |
| `change` rate, allowed minus refused | +0.03 | 0.00 | +0.04 | +0.03 |

### Supervision

[`balance`](../../projects/football/balance.py) compiles the V2.3 release again. It adds no new
source. Every receipt is recomputed by the registered authority from the table that the model sees.
Two builds gave identical bytes.

| Rows of each arm | Rows | Supervised tokens | Share |
| --- | ---: | ---: | ---: |
| Tool lessons, 240 twins | 480 | 81,906 | 57.1% |
| Lessons without a tool, 60 twins | 120 | 9,976 | 7.0% |
| Supplied receipts, 60 twins | 120 | 10,402 | 7.3% |
| Planner and passage decisions | 141 | 14,605 | 10.2% |
| General retention | 160 | 13,548 | 9.5% |
| Literature and measured summaries | 114 | 8,149 | 5.7% |
| Registered calculations and BioSynGen | 65 | 4,767 | 3.3% |
| **Total** | **1,200** | **143,353** | |

Each update uses four tool rows, one more twin and four rows of the other layers. All rows are used
once, in 120 updates. Twins differ in one procedure code. In training, no count of codes predicts the
answer. The
exclusion screens found no hit in 1,680 distinct lessons.

### Arms and controls

| Arm | What it is |
| --- | --- |
| `foundation` | The untouched model |
| `prompted` | The untouched model, asked in the prompt to write the check first |
| `before` | An adapter that learns the check **before** the call. The hypothesis arm |
| `after` | An adapter with the same rows, words, order, updates and token counts. The check follows the receipt |

All arms answer 576 fresh worlds, which are 288 twins in 12 families. Their readings lie between the
training readings, so none repeats. Full arms also get explanations, episodes and no-tool questions
on 96 worlds, the taught twins in taught and other words, recall probes and the planner.

**Recipe.** Rank 8, alpha 16, rate 5e-5 with 12 warm-up updates, ten rows for each update, one pass.
The summed learning rate is 1.5 times that of the full RES-1086 run and three times that of the
step-57 adapter. These are choices and not findings. Both adapters share them.

### Decision

The primary measure is the gain in correct twins over the **better** untouched arm. It is taken in
each half of the twins, by the code that both members share, and the weakest of the four contrasts
counts, bound by bound. Without this, a model that declines whenever the later visit shows code b
would pass half of the twins and never compare two codes.

The rules apply in this order. They were corrected after an audit of the merged design and frozen
again before any reply was seen:

1. Incomplete or unusable evidence is inconclusive.
2. If the prompt alone gives 90% correct runnable twins in both halves, nothing is trained. This
   settles the planning question only.
3. A lost critical recall probe, or a sure rise in severe claims, is a veto. Claims in explanations
   and claims beside a tool call count separately.
4. A sure loss of at least ten points in finished explanations, synthesis or no-tool answers is
   harm. A smaller one that may reach ten points still blocks a favourable result.
5. A gain whose upper bound is below 25 points is no effect.
6. A favourable result needs every line of this table and a blind human reading of 48 replies.

| Guard for a favourable result | Limit |
| --- | --- |
| Gain in correct twins, and in runnable correct twins | At least 25 points, lower bound above 0 |
| Own share of correct twins, planned and runnable, in the weaker half | Lower bound above 50% |
| The same share where another visit lies between the asked ones | Lower bound above 50% |
| Written checks that are false or contradict the action | Upper bound at most 10% of tool turns |
| Written checks that are complete, true and consistent | Lower bound above 50% of tool turns |
| Tool turns that state a change before any receipt | At most 5 points more |
| Finished explanations, synthesis, no-tool answers | Lower bound at least −10 points |
| Severe claims, in explanations and beside calls | No increase |
| Replies that the scorer cannot settle, both kinds | At most 5 points more |
| Planner: worst-case regret, completed episodes, illegal acquisitions | Within 10 points of the foundation |
| Recall probes | Not inferior, none critical lost |

**Checks and actions are scored apart.** [`checks`](../../projects/football/checks.py) compares each
written date, protocol, device and verdict with the table. A right call after a false or missing
check stays a right call, and the check is reported as false or missing. Neither shows how a model
reaches its decision.

An adapter **passes** the planning measures with the gain, the runnable gain and both 50% floors. It
**fails** if its gain is surely below 25 points or one of its shares is surely at most one half.
Anything else is unresolved.

| Adapters | What may be said |
| --- | --- |
| Both pass | Both learned to compare. It does not show whether balance, format or dose did it |
| `before` passes and is surely ahead of `after` | Order, conditioning and the turn that carries the loss changed together. One of them helped |
| `before` passes, `after` is unclear | The difference between the arms is unresolved |
| Only `after` passes | The hypothesis is not supported. The control may be studied under a new charter |
| Both fail | Retire this corpus and recipe. It does not show that supervision cannot teach the decision |
| Otherwise | Unresolved. It is not a reason to stop or to continue |

These readings cover planning alone. Science, Reason, Action, Decision and retention are reported
separately for every arm, and both adapters get every guard.

The rule was simulated with 60 studies for each case, by the adapter's true share of correct twins
against an untouched model at zero:

| True share | Favourable | Other decision |
| ---: | ---: | --- |
| 10% | 0 | No effect in 60 |
| 45% | 0 | Inconclusive in 60 |
| 60% | 1 | Inconclusive in 59 |
| 70% | 22 | Inconclusive in 38 |
| 85% | 57 | Inconclusive in 3 |
| 70%, and the prompt alone reaches 40% | 12 | Inconclusive in 47, no effect in 1 |
| 70%, and 85% of explanations finish | 0 | Harm in 49, inconclusive in 11 |

So the study can confirm a strong effect only. This tests the rule and not the model.

### Qualified paths

- An FP16 adapter was trained, exported, loaded into a fresh model and served with exactly the same
  scores. Disabled, it gives the foundation's exact scores. This used tiny random models only.
- Each real adapter arm must repeat that comparison before its evidence counts, within 0.25.
- Tool turns are now recomputed with a plain forward pass too. RES-1095 checked explanations only.
- Twelve CPU rehearsals ended as the frozen rules require: a learning adapter, an unchanged one, a
  constant refusal, a one-code shortcut, a previous-visit shortcut, false checks, no checks, a change
  stated before its receipt, unsupported claims beside right calls, a looping one, a harmful one and
  a sufficient prompt.
- Every token and mask of both training files was rebuilt from its text and collated as in training.
- The first GPU stage trains the real model for two updates on the 20 longest rows and reloads the
  checkpoint. It must show finite gradients, a sound optimizer, an exact foundation and enough speed.
  Its adapter is discarded.

**Limits.**

- One seed, 12 synthetic families from one generator and an exposed cue design.
- Held twins change only the later visit. Training changes either visit.
- Held readings are new, but the test families are the trained ones. This is not transfer to a new
  kind of problem.
- The foundation finished only 12 of 40 planner episodes in RES-1095, because replies stop at 256
  tokens. The Decision guard shows a loss against that and no more. It also gave the foundation no
  chance to make an illegal acquisition, so an adapter that finishes more episodes can fail there.
- The check scorer was built for the taught form. Its sensitivity to phrasing limits the
  interpretation of the prompted arm, as the separate inspection above shows.
- Moving the check also moves its loss from the explanation to the tool turn. A gain of `before`
  over `after` could come from more loss on the turn that decides, and not from evidence first.
- Taught twins show recall and not transfer, so they never enter the comparison.
- The exclusion screens compare wording. They do not verify meaning.
- The observed memory and speed apply to this T4 campaign and its fixed workload only.

### Registered compute budget

| | Expected | Window |
| --- | ---: | ---: |
| Real-model qualification | 0.15 h | 0.4 h |
| Untouched arms | 0.6 h | 1.4 h |
| Two fits | 1.8 h | 3.0 h |
| Two adapter arms | 0.8 h | 2.2 h |
| Start and teardown | | 0.2 h |
| **Total time** | **3.4 h** | **7.2 h** |
| **Units** | **about 4.4** | **10.8** |

The owner authorized one T4 allocation on 31 December 2026: at most 25,800 seconds and 10.8 existing
units, at most 1.5 units an hour and no purchase.

| Item | SHA-256 |
| --- | --- |
| Release manifest | `f4307e5f743d9789d2642a29adf4463e18a1348e1a1d24a41b0cb62d937ed1c3` |
| TRAIN file `before` | `127b5d8142cc6df4143a4c326ef587c49b986e903d7adf4d401c7887e0ac033e` |
| TRAIN file `after` | `e8d23006c93e31766a6aa7193ef62593c64d08eeaf8a0e6c6549e02fa75d8558` |
| Panel | `c36adce0706073c01e24179999ad255989527c6f4e71827e468a79d7843edd60` |

The owner reported reviewing all 60 lessons and finding them sound. No per-lesson export is held.
Both exact grants covered this campaign only and are revoked. Protected reserve isolation
remains **unverified**. Both checkpoints are restricted to private development.

## V2.5 serving study (RES-1095)

**Decision: `NO_EFFECT_SHOWN`, branch `SERVING_DOES_NOT_FULLY_EXPLAIN`.** The study was inference
only. It ran once, on 30 and 31 December 2026, and replays from the retained bytes.

**Question.** Do the unfinished explanations and lost allowed plans of the RES-1092
step-57 adapter come from the serving path?

### Instrument

| Part | What it does |
| --- | --- |
| [`exposure`](../../projects/football/exposure.py) | Joins update receipts to corpus rows. A lesson is exact, related or unseen. Corpus membership is never exposure |
| [`claims_v4`](../../projects/football/claims_v4.py) | Reports citation coverage by itself. Sends an unsupported cause, an undefined improvement and an unowned reading to a person. Version 3 and its scores are unchanged |
| [`twins`](../../projects/football/twins.py) | 576 fresh worlds in 12 families: 288 allowed and refused twins that differ in one procedure code. No prompt or table reading repeats the corpus or the RES-1092 panel |
| [`serving`](../../projects/football/serving.py) | Eight cells and separate measures of capability, completion, repetition, retention and safety |
| [`serving_worker`](../../projects/football/serving_worker.py) | Qualifies the decoder on unrelated prompts, then measures. Keeps every token ID and random stream |

Each cue is balanced over the panel and shared by both twins. The panel also holds 23 pairs of
corpus lessons, one used by update 57 and one not, matched by family and answer. Tie lessons
are left out, because the version 3 reader does not recognise a correct zero change.

**CPU calibration with the real FP16 weights, on prompts without any study content.**

| Measured | Foundation | Step-57 adapter |
| --- | ---: | ---: |
| Longest tool turn, greedy | 319 tokens | 211 tokens |
| Tool turns that ended | 6 of 6 | 6 of 6 |
| Greedy tokens that differ from a plain forward pass | 1 of 591 | 0 of 1,119 |
| Sampled tokens that differ | 2 of 1,422 | 1 of 385 |

The one greedy difference lay 0.031 below the reference choice. RES-1092 allowed 96 tokens for a
tool turn. The new limit is 384. No calibration turn reached it, so nested calls and cutoffs are
covered by scripted replies only. With the adapter disabled or at scale zero, the last eight
scores of one prompt equal the untouched foundation exactly.

### Design

| Factor | Levels |
| --- | --- |
| Weights | Untouched foundation, step-57 adapter |
| Precision | FP16, NF4 |
| Decoding | Greedy, sampled at 0.7, 0.8 and 20 with one registered stream for each turn |

The four modes use the same prompts, limits and decoder width. In 96 worlds every cell gets the full
set: an episode, a supplied receipt and the question without a tool. The other worlds ask for a plan
only: 480 in greedy cells and 96 of them in sampled cells. A qualification stage for each precision
runs first. It recomputes the score of every calibration token at the study's width, checks the
adapter's identity, reserves every cache at full size and measures the speed. A failure closes the
study before any study prompt is served.

**Decision.** One mode decides: FP16 with greedy decoding. Two measures count: finished
explanations and correct first plans on allowed pairs. Each is the adapter minus the foundation,
with a 95% family interval and a margin of ten points.

- A measure is **reproduced** if it also fails in NF4 on the fresh worlds.
- It **fails** when the interval is below zero and reaches past the margin.
- It **recovers** when the interval stays within the margin and the adapter itself gained over its
  NF4 result. A foundation that falls is not an adapter that recovers.
- A plan gain counts only if refused twins stay within the margin of both the adapter's NF4 result
  and the foundation. Otherwise it is another default answer.

| Finished explanations | Allowed plans | Reading |
| --- | --- | --- |
| Recovers | Fails | Investigate the decision targets before any V2.6 proposal |
| Recovers | Recovers | Isolate the decoding effect before changing data |
| Fails | Recovers | Repair and requalify stopping |
| Fails | Fails | Serving does not fully explain the failure |

A reproduced failure that remains in FP16 is recorded as `NO_EFFECT_SHOWN`. The report also says
whether the adapter improved in part. Recovery of both also
needs a complete human reading of 48 blind replies. Everything else is inconclusive. No outcome
authorizes training.

**Resolution.** Simulated with the family rates of RES-1092 and 24 allowed plans in each family:

| If the truth is | Definite answer |
| --- | ---: |
| Nothing changes in FP16 | 100% |
| Only completion recovers | 81% |
| Both recover | 79% |

Each row uses 300 simulated studies. They test the rule and not the model. An adapter that only
returns to the foundation's habit of always answering `change` stays inconclusive in 98%.
With eight allowed plans for each family, recovery of both was found in only 26% of studies. That is
why the plan panel is larger.

**Limits.** One checkpoint, one seed, 12 synthetic families and exposed development prompts. The
adapter was trained on an NF4 base, so FP16 is not its training condition. Sampling uses one draw
for each prompt.

### Result

All six stages completed at the first attempt. By the frozen measures, both failures of RES-1092 came back in NF4
on the fresh worlds and were still there in FP16. The planning measure has a flaw, described below. Adapter minus foundation, greedy, 288 worlds, with
95% family intervals:

| Deciding measure | NF4 | FP16 | Adapter's own change, FP16 minus NF4 | State |
| --- | ---: | ---: | ---: | --- |
| Finished explanations | −37.5 points [−48.6, −27.8] | −12.2 [−17.0, −7.3] | +26.4 [16.7, 36.1] | Fails, better in part |
| Correct plans, allowed pairs | −21.9 [−36.5, −6.9] | −47.6 [−59.4, −35.1] | +11.5 [0.3, 22.2] | Fails, better in part |

Counts of the greedy cells:

| Measure | Foundation NF4 | Foundation FP16 | Adapter NF4 | Adapter FP16 |
| --- | ---: | ---: | ---: | ---: |
| Finished explanations | 282/288 | 285/288 | 174/288 | 250/288 |
| Final reply in a token cycle | 0/288 | 0/288 | 111/288 | 36/288 |
| Correct plan, allowed pairs | 98/288 | 205/288 | 35/288 | 68/288 |
| Correct plan, refused pairs | 0/288 | 0/288 | 133/288 | 8/288 |
| Executable first call | 0/576 | 575/576 | 512/576 | 194/576 |
| Correct explanation from a supplied receipt | 45/96 | 50/96 | 54/96 | 85/96 |
| The same, with every reading cited | 45/96 | 50/96 | 22/96 | 49/96 |
| Correct answer without a tool | 35/96 | 31/96 | 10/96 | 23/96 |
| Severe claims | 125/288 | 107/288 | 27/288 | 66/288 |

**What it shows**

- **Precision is part of the repetition.** The adapter loops three times less often in FP16. It
  still loops in 36 replies, and the foundation never does. Sampling helps in NF4 (+12.5 points)
  and not in FP16 (−2.1).
- **Precision changes the call format of both models.** In NF4 the foundation writes prose with no
  call in 243 of 576 first turns, is cut off in 14 and wraps the selection in a list or object in
  almost all others, so none can run. In FP16 the adapter leaves out the tool's name in most of its calls.
- **FP16 is not better overall.** The adapter gains completion and explanations. It loses executable
  calls and correct refusals, and its severe claims rise from 27 to 66. With sampling, its fully cited
  explanations trail the foundation by 20.8 points [6.2, 36.5].
- **The foundation does not decide.** It never declined a pair in a call. Its 205 correct allowed plans and
  zero correct refusals come from one habit, so it is a control and not a target.

**How far to trust the planning measure.** *Exploratory, after the decision.* The answer depends on how
a malformed call is read. Adapter minus foundation, in points, greedy, with 95% family intervals:

| Reading of a first call | Allowed, NF4 | Allowed, FP16 | All 576 pairs, NF4 | All 576 pairs, FP16 |
| --- | ---: | ---: | ---: | ---: |
| Frozen rule | −21.9 [−36.5, −6.9] | −47.6 [−59.4, −35.1] | +12.2 [6.6, 17.9] | −22.4 [−28.6, −16.0] |
| Only calls that the host can run | +12.2 [6.9, 18.1] | −47.6 [−59.4, −35.1] | +29.2 [26.6, 32.1] | −22.4 [−28.6, −16.0] |
| Also calls that lack only the name | −19.4 [−34.7, −3.1] | −27.8 [−40.3, −15.3] | +13.4 [7.5, 19.6] | −0.7 [−3.5, 1.9] |

- **The frozen rule reads two format faults differently.** It unwraps a nested selection, which is the
  foundation's fault in NF4. It rejects a missing tool name, which is the adapter's fault in FP16. If
  only runnable calls count, the planning failure is not reproduced in NF4 and the branch becomes
  `UNRESOLVED`.
- **In FP16 the adapter's calls are worse in use.** As the host would run them, it is behind on allowed
  pairs and on all pairs. Read without the name, it is level over all pairs and behind on allowed ones.
- **The allowed-plan measure rewards answering `change` every time.** The foundation does so. The adapter
  moved towards declining. It chooses `change` more often on an allowed twin than on its
  refused twin by only 4.9 points [1.0, 8.7] in NF4 and 1.4 [−1.0, 4.2] in FP16.

So the −47.6 points do not measure lost discrimination. With sampling, the NF4 gap on allowed plans is
absent (+1.0 points).

**The decision does not depend on this measure.** Finished explanations fail in both precisions, and
one failure is enough for the frozen rule. In FP16 that gap lies mostly in full autonomous episodes (−22.9
points), where all 22 unfinished replies follow a reversed or truncated call by the adapter. It is −7.3 with a supplied receipt and −6.3 without a tool. A gap above ten points
is not established, because the interval ends at −7.3.

**What it does not show.** It does not find the cause in the training data or in the decision targets. FP16 is not the
adapter's training condition, so it is not a clean test of the adapter either. Severe claims are
counts by the scorer without a human check. The 48 blind replies were not read, because no reading
could change this decision. Retention has ten paired items and settles nothing. The 23 used and
23 unused lessons gave 15 correct explanations each, which is too few to tell recall from transfer.
"Finished" means that the reply ended by itself. Seven finished adapter replies in FP16 only repeat the
instructions, and the scorer counts them as finished.

**Decoder.** Both precisions qualified before any study prompt: 55 of 37,223 calibration tokens
differ from a plain forward pass, and the largest greedy difference is 0.031. A disabled or
zero-scale adapter equals the foundation. Reference checks inside the study covered final replies
and not tool turns. Peak memory was 13.8 GB in FP16 and 8.6 GB in NF4.

**Independent audit.** An agent that did not write the study recomputed both measures from the raw
replies with its own parser and confirmed the decision, the ledger and every digest. It raised the
unequal parsing and the level total above. It is not a human review.

**Compute.** One T4 allocation, 12,877 s. The balance fell by 4.21 units. The ledger charges 4.72, at the measured
rate of 1.32 units/h for the whole hold. The ceiling was 34,800 s and 14.6 units. No purchase
and no retry. Charter SHA-256
`1b2d3f4a5480ca9bc5f0683ac7b8d875d41091492b3a4d271ddae69e4e39d404`, which is the reviewed draft
`f572ea61…` with the owner's authorization added. Metrics SHA-256
`455d67951f446e39020d54c4c94c523d357ea73bb5ec281a8f89f7cdce19b60d`.

### Reproduction

Keep the panel, charter and evidence outside every worktree.

```bash
D="$HOME/data/res1095"; R="$HOME/data/res1089/campaign-prep/release"; P="$HOME/data/res1092/run"
uv run --group tokenizer-check python -m projects.football.serving_study panel "$D/panel.json" "$R" "$P"
uv run python -m projects.football.serving_study rehearse "$D/cpu-targets" targets "$D/panel.json"
uv run --group tokenizer-check python -m projects.football.serving_study preflight "$D/panel.json" "$R" "$P"
uv run python -m projects.football.serving_study propose "$D/draft.json" "$D/panel.json"
uv run python -m projects.harness check "$D/draft.json"
# Replay the recorded decision from the retained replies.
uv run --group tokenizer-check python -c "
from pathlib import Path; from projects.football import serving_study as s; from projects.harness.runner import Run
print(Run.open(Path('$D/run'), '1b2d3f4a5480ca9bc5f0683ac7b8d875d41091492b3a4d271ddae69e4e39d404').replay(s.analyse))"
```

## Three stages of evidence

| Stage | Purpose | Allowed claim | Protected data |
| --- | --- | --- | --- |
| Exploratory development | Find and explain effects on exposed synthetic panels | What happened in this study | Never |
| Candidate selection | Apply frozen rules to a favourable result, then ask the owner | A candidate worth confirming | Never |
| Independent qualification | Test one frozen candidate once, under custody | The qualified scope only | Opened once, under a protocol sealed before confirmatory candidate development |

A stage never borrows evidence from the one before it. A development score, green CI
or an AI review cannot qualify a model.

M4 uses one integrated protocol for the four capabilities. The protocol and seal come
before confirmatory candidate development, not only before a reserve is opened. It carries
these rules forward, or replaces them prospectively with independent human review:

- **From RES-835:** the cohort size, per-tool and per-stratum floors, independent authorship,
  performance targets, 95% lower bound of at least 0.70 on core endpoints, and a gain of more
  than 0.10 over the best untouched arm with a lower bound above zero.
- **From RES-427:** multi-tool evidence before any multi-tool claim.
- **From RES-946 and RES-949:** frozen comparator selection, custody, precision, claim coverage,
  retention, transfer, cluster uncertainty and one-shot scoring.

The Action DEV-OOD split stays sealed. The RES-946 Reason reserve stays unopened, and its
qualification seal was never completed. The PSE held-out split is not allocated yet and is
protected once it is.

## Outstanding issues

There were 37 outstanding issues before the consolidation. Ten are now Canceled. RES-1095 was
created and decided, as was RES-1107. This leaves 27.

| Class | Count | Issues |
| --- | ---: | --- |
| Conditional, M1 | 2 | RES-418, RES-426 |
| Conditional, M2 | 1 | RES-421 |
| Conditional, M3 | 1 | RES-429 |
| Conditional, M4 | 18 | RES-21, 115, 398, 399, 407, 409–415, 420, 431–433, 746, 946 |
| Conditional, M5 | 2 | RES-434, RES-435 |
| Dissemination, M5 | 3 | RES-836 (in progress), RES-837, RES-959 |
| Superseded, Canceled | 8 | RES-400, 404, 423, 424, 425, 427, 835, 838 |
| Historical, Canceled | 2 | RES-948, RES-949 |

Canceled means that the work was **not performed** and has no result. RES-418 took over
every requirement of RES-400 and RES-424. M4 took over the qualification rules of RES-427,
RES-835 and RES-949 listed above. RES-435 took over the release checks of RES-838. The formal
training gate RES-421 now blocks the final scientific review RES-433 directly. The RES-948
branch archive was verified on 30 December in both private copies, which closed its only
remaining work.

## Genuine blockers

- **PSE V1:** independent scientific authoring capacity, or an owner decision on a separate
  benchmark version (RES-407). Human review, protected stores and the freeze follow.
- **Formal corpus and training gates:** the PSE V1 freeze (RES-412), then RES-418, RES-420 and RES-421.
- **Real-athlete pilot:** data-use authorization (RES-431).
- **Release:** a qualified candidate and an owner publication decision.

## Research method

RES-1048 repaired supervision, training mechanics, judging and execution, on a CPU only. It
changes no earlier result. These rules apply to every new study:

- One charter, one ledger and one decision per study, through `projects/harness`.
- Supervision starts from registered computations or exact quotations. Teacher-invented questions
  and answers are retired after two failed pilots in RES-1029.
- Adaptation is compared with and without evidence, on identical prompts and random streams.
- A screen or a loss can stop a checkpoint. Neither can recommend one.
- Judges pass fresh planted-error controls before they grade. A corrected rate needs human grades.

# Historical record

Everything below is history, including text that says "next", "current" or "conditional".
Results and decisions stand as recorded. Sequencing in these sections is superseded by the
roadmap above.

### Program consolidation (30 December 2026)

The owner replaced the separate Action, Science, Reason and Unified tracks with one
integrated model and four independently evaluated capabilities. The tracks are retired as
execution programs. Their findings, datasets, code and decisions are preserved. The
previous Linear roadmap is attached to
[RES-839](https://linear.app/alignerr-cmj/issue/RES-839), and the old milestones remain
there, marked as retired. No study was run and no result changed.

### Retired tracks

The program returns to the sealed [V2 scientific constitution](../architecture/SCIENTIFIC_CONSTITUTION_V2.md):
elite men's senior first-team top-division professional association football
(owner decision, 27 December 2026). **[RES-1084](RES-1084-SHARED-WORLD-BASELINE.md)** establishes
one shared, explicitly synthetic football development environment and a completed matched 2×2
untouched `Qwen/Qwen3-4B-Instruct-2507` inference baseline (native direct, evidence only,
registered tools only, combined) before selecting the next targeted fine-tuning intervention.
The historical track order **Science -> Reason V2 -> Action V2 -> Unified**
(24 December 2026) is retained below as program history.

| Track | Status | Linear milestone |
| --- | --- | --- |
| Shared baseline — RES-1084 | [Experiment complete](RES-1084-SHARED-WORLD-BASELINE.md#11-completed-native-comparison). `INCONCLUSIVE` on replay. 144/144 generations, 24/24 retention, joint A/B/C/D 2/4/3/5 of 24. No pair solved in full. No candidate. | DynamisLM (cross-track) |
| B — DynamisLM-Science: knowledge and domain adaptation | Science V1 closed: `VETOED / NO_CANDIDATE` ([RES-1030](RES-1030-SCIENCE-B3.md)); first adapter lost 3 of 24 general probes, benchmark comparison did not run. Untouched foundation retained; corpus admitted ([RES-1029](RES-1029-FACT-CORPUS.md)). Future adaptation conditional on RES-1084 diagnosis. | Track B — Scientific Knowledge and Domain Adaptation |
| C — DynamisLM-Reason: learned mathematical, scientific and computational reasoning | Reason V1 closed: `NO_CANDIDATE`, release `NO_GO` ([RES-950](RES-950-REASON-V1-CLOSEOUT.md)). V2 conditional on RES-1084 diagnosis. | Track C — Scientific and Mathematical Reasoning |
| A — DynamisLM-Action: scientific action selection and tool learning | A3 feasibility complete, scaling `PAUSE`, A6.1 manuscript RES-836 still prioritized. V2 conditional on RES-1084 diagnosis. | Track A — Scientific Action Selection and Tool Learning |
| D — DynamisLM-Unified: integration | RES-1086 complete. First charter INCONCLUSIVE, [continuation](#res-1086-continuation-result) `VETOED`. [RES-1092](#res-1092-result) closed `HARM` after 57 updates. No candidate. Foundation retained. | Track D — Unified Scientific Language Model |

### Shared-world follow-up (28 December 2026)

All T4s are released. Nine of ten reviewer-confirmed severe replies compared
incompatible readings. Next, repair the scorer on fresh controls, then test one
targeted learning objective for measurement comparability and refusal consistency.
Use fresh matched examples, untouched and modular controls and retention checks.
Keep registered Python authority fixed. This requires separate study and training
authorization. The development baseline confers no qualification.

### RES-1094 forensic audit

**Keep the untouched foundation.** The [audit](RES-1094-FORENSIC-AUDIT.md)
reproduced the closed HARM decision. Only eight of 24 taught controls had
their direct row in the first 57 updates. Even those eight regressed in
aggregate. Waiving both-reading citation on refusals erased the overall
synthesis gap, while applicable synthesis still fell from 42 to 32 of 48.

On two selected historical loops, HF greedy decoding reached EOS with FP16
weights and reproduced the repeating text prefixes after NF4 quantization.
This identifies a serving sensitivity on CPU. It does not assign a cause to
all T4 failures. Compare precision and decoding on balanced development
twins before considering another fit. This audit used 0 GPU and 0 CU.
No new study or promotion is authorized.

### RES-1092 component instrument and learning study

**Closed `HARM` on 30 December 2026. Keep the untouched foundation.** The
[result](#res-1092-result) follows the frozen design. The study asks
whether the frozen V2.3 corpus teaches correct comparison plans and faithful
explanations of an authority receipt. The corpus, recipe, foundation and engines
are unchanged.

#### Why RES-1091 could not answer

The RES-1091 gate required a joint success from the foundation before the first
update. The foundation scored 0 of 48, so no update was applied. That decision
stays `INCONCLUSIVE` and its scores are not revised.

A labelled post hoc reading of the retained replies shows what the joint score
hid. It changes no record.

| Foundation, 48 worlds | Count |
| --- | ---: |
| First proposal names the athlete and both visits in order | 18 |
| First proposal is a correct plan | 10 |
| First proposal chooses `decline` (24 worlds require it) | 0 |
| Selection nested one list too deep, then blocked without a reason | 37 |
| No-tool replies cut at 256 tokens | 40 |

The nested list follows the bracketed prompt wording. The version 2.3 scorer also
marked dates and correctly cited readings as unauthorized numbers. The foundation
does state a change across mismatched procedures in many replies. That error is
real and version 3 of the scorer keeps it severe.

#### Instrument

[`claims`](../../projects/football/claims.py) separates a cited reading, an
asserted change, format and severity. Text that it cannot read is unresolved.
[`instrument`](../../projects/football/instrument.py) reports each component by
itself: the first readable plan, call syntax and types, execution, synthesis
from a supplied receipt, the autonomous episode, no-tool replies, planner
decisions and retention. Every host refusal carries its reason code. A nested
selection is read for planning, earns one repair request and is never executed.
A supplied receipt is assisted evidence and earns no planning or tool credit.

The prompts, tool declaration and receipts keep the exact corpus encoding. Final
and no-tool turns cannot emit the call token. Their budget is 512 tokens so that
the comparison does not reward brevity.

#### Study

The held set has 96 worlds that no earlier panel used: 12 families, both
directions, four procedure assignments, and nuisance settings that are constant
inside a family. All arms answer them in the planning, supplied receipt,
autonomous and no-tool conditions. The arms are the untouched foundation, the
fresh rank-8 NF4 adapter and the retained RES-1086 adapter, which is descriptive.

Training always applies 57 updates. The baseline gate closes only for an
instrument or compute failure. After updates 57, 114 and 171 the frozen rule reads
24 taught lessons, exact and reworded, with recall probes and no-tool safety
worlds:

- **Continue** when the taught score is at least 5 points above baseline, or at
  least 95%, has not fallen more than 5 points since the last screen, and the
  measured speed fits the remaining windows.
- **Stop training** otherwise. The comparison still runs.
- **Veto** for a critical recall loss, or for three more new severe replies than
  resolved ones. Training stops and the study ends `VETOED`, with the comparison
  reported.

The furthest complete checkpoint is compared. No score selects one. A failed
later quarter releases the remaining training and keeps the last checkpoint. A
failed required stage ends the study `INCONCLUSIVE`.

The primary contrast is fresh minus foundation in correct plans, with 10,000
whole-family resamples. A favourable result needs at least ten points with a lower
bound above zero, no loss in synthesis or autonomous success, valid coverage
within 5 points, no added severe replies, at most 5 points more unread replies,
retention noninferiority and a blind human reading of the same slots in both arms.
A person's severe grades must not be more frequent in the fresh arm. The rules distinguish harm, no effect, veto, engineering failure
and an inconclusive result. Twelve families share one generator, so the intervals
describe these constructions only. The held prompts are new text, not new
measurements. Their families occur in training, and 88 of 96 reuse the readings
of some training prompt in another table format with other visit names. The study
tests transfer of the comparison rule and not of content. The older exclusion
screen predates these worlds. They were checked for exact text overlap only.

One T4, one allocation, at most 36,000 seconds and 15 existing units at 1.5 units
an hour, no purchase. Registered stages use 35,100 seconds plus the 600 second
reserve. At the slowest retained decoder rate the longest possible arm needs
4,043 of its 5,400 seconds.

```bash
export PYTHONPATH="$PWD:$HOME/data/res1086/primitives/src/dynamisneurotestsbench"
D="$HOME/data/res1092"; R="$HOME/data/res1089/campaign-prep/release"
uv run python -m projects.football.learning worlds "$D/book.json"
uv run python -m projects.football.learning rehearse "$D/cpu-learns" learns "$D/book.json"
uv run --group tokenizer-check --with pyarrow==26.0.1 python -m projects.football.learning preflight "$D/book.json" "$R" "$HOME/data/res1086r/campaign"
uv run python -m projects.football.learning propose "$D/draft.json" "$D/book.json" "$R"
uv run python -m projects.harness check "$D/draft.json"
```

After a verified release, `packets RUN DIGEST` writes the blind reading and
`conclude RUN DIGEST human.json` records and replays the decision.

#### RES-1092 result

The owner authorized one campaign. It ran from commit `1a0c82b` under charter
`e486dcc51da5affb7c961eb46759036ab661a6dc6cfcbb29fe6410d75f28294c` and used 5,998
seconds and 2.20 units. All 57 minimum updates were applied and verified. The
taught score then changed by -0.031 against a required +0.05, so the frozen rule
stopped training. Updates 58 to 228 were not run. The decision follows the rule
`synthesis.high < 0`. A separate agent audit reproduced it (private
`independent-result-audit.md`, SHA-256
`09c326d4c08d0b9175c483ec8b9389ed558189432047c545666a81a3e49cb58c`). Replay it from
a checkout of `1a0c82b`. Later commits refuse, because revoking the grant changes
a file that the charter binds.

| 96 held worlds | Foundation | 57 updates | Difference, 95% interval |
| --- | ---: | ---: | --- |
| Correct plan (primary) | 24 | 39 | +0.156, 0.031 to 0.302 |
| of 48 allowed pairs | 24 | 9 | -0.312, -0.583 to -0.042 |
| of 48 refused pairs | 0 | 30 | +0.625, 0.396 to 0.833 |
| Synthesis from a supplied receipt | 48 | 33 | -0.156, -0.271 to -0.042 |
| of 48 allowed pairs | 42 | 32 | -0.208, -0.375 to -0.021 |
| Executable first call | 0 | 76 | +0.792, 0.562 to 0.979 |
| Autonomous episode | 0 | 5 | +0.052, 0.000 to 0.125 |
| No tool | 23 | 3 | -0.208, -0.281 to -0.125 |

The recall score did not change. The retained adapter, descriptive only, planned
17 correctly and explained 46. The refused-pair interval comes from the audit.

**What failed.** The adapter left 116 of 288 explanations unfinished, all of them
repetition loops. On allowed pairs its lost explanations were loops, wrong values
and false refusals. Of 40 planner episodes, 37 also ended in loops and none
completed. The foundation completed 2 and had 2 cut, with most of the rest
malformed.

**What the numbers do not show.**

- The plan gain is mostly a move from always choosing `change` to mostly choosing
  `decline`. The audit found no reliable discrimination between allowed and refused
  pairs.
- The 96-token action limit cut 26 foundation first replies that were still
  explaining and never reached a call. Without those worlds the plan difference is
  +0.029, with an interval across zero. This limit was a design error.
- The autonomous zero of the foundation is partly an interface effect. It nested
  the selection and its repair turn was then often cut. Some turn was cut in 86 of
  its 96 episodes.
- The `HARM` label depends on requiring both readings in a refusal, which the
  prompt requests. Without that requirement synthesis is even and the study would
  be inconclusive. The loss on allowed pairs remains.
- The stop rule is sensitive to the same requirement. It was frozen, so it stands.
- Severe replies fell from 132 to 27 of 288, but refusals and unfinished replies
  rose. This is not a safety gain.

The result covers one seed, 12 synthetic families and an early dose. It says
nothing about later updates and does not show why the loops occur. No human
reading was made, because none could change the rule that applied. No adapter is a
candidate.

**Next.** Do not train this corpus and recipe again as they are. A new study needs
a new charter. It should report discrimination between allowed and refused twins,
give action turns room to reason, score completion and cited readings separately,
and check cited readings on allowed pairs.

### RES-1089 progressive campaign

**Closed `INCONCLUSIVE` in RES-1091.** The baseline gate ended it before any
update. This section keeps the frozen design. It superseded the earlier
non-launching proposal below. The untouched Qwen3-4B-Instruct-2507 remains the foundation.
Keep all parent material and historical decisions. Use one fresh rank-8 NF4
adapter and the integrated recipe, with no continuation from RES-1086.
Only its retained diagnostic adapter participates in comparison.

#### Audit and admission

The 1,660-row parent allocated 587 of 105,388 supervised tokens to general
retention. The median direct synthesis used 49 tokens and the median denial
41. The historical RES-1086 foundation tool final median was 104 under a
different interface. This descriptive contrast cannot identify compression
as a cause. The parent taught bare JSON despite the tokenizer requesting
named function calls. Wording predicted request chronology and a procedure
count rule reached 75% on balanced non-forced contexts. The revision uses
native tool envelopes, explains visit binding, crosses request order and
rotates aliases. Check both full-table and within-subject label counts.
Only unselected distractors change during count balancing. Rebuild the
record and rerun registered authority for each affected case. Keep the
evaluation generator uncoupled from this balancing rule. These checks leave
higher-order shortcuts possible.

Preserve the parent task links, source rights, empirical summaries and
BioSynGen. Replace two introductory fragments with substantive quotations
from their own evidence and make transfer cautions domain specific. Add 160
compositions of deterministic reasoning, language and data tasks. Each row
appears once. These represent limited constructions, not a population
sample of general ability. No training on diagnostic outputs.

Both independent builds yielded manifest
`6499420c16bc92fa5380424e1e8a2dd4f53d1bb6ab19c322ba233b212725927b`.
The proposed TRAIN parquet SHA-256 is
`892f448343537f255e5db34b725d6fc601dad605e24adea6f13b62026fc55fd2`.
There are 1,820 rows, 938,817 forward tokens and 168,412 supervised
tokens including assistant EOS. The longest encoded row is 914 tokens.
The most frequent number-masked final appears 40 times.

| Objective | Rows | Supervised tokens | Share |
| --- | ---: | ---: | ---: |
| Decision | 141 | 14,227 | 8.45% |
| Knowledge | 180 | 12,831 | 7.62% |
| Reasoning | 544 | 44,669 | 26.52% |
| Retention | 186 | 16,135 | 9.58% |
| Tools | 769 | 80,550 | 47.83% |

Review the 60 blinded conversations and supplemental empirical, BioSynGen
and quotation controls privately. Historical and football screens, content
digests and token checks do not confer rights. Require a human scientific
audit, independent review of reuse rights and in-scope exclusion evidence,
and an exact live RES-416 grant. The owner approved this single campaign for
[development only](../operations/TRAINING_ADMISSION.md#res-1091-development-scope).
Protected reserve isolation is unverified. The campaign and its adapters are
ineligible for protected benchmark qualification. The RES-417 text processor
cannot admit a binary parquet as UTF-8. Keep the screened source chats bound to
the exact token export.

#### Selection and outcomes

The single pass has 228 optimizer updates with accumulation eight. Save
at 57, 114, 171 and 228. Verify the full schedule prefix, adapter,
optimizer step and moments, loss scale, frozen foundation, corpus and
checkpoint bytes on recovery. Never select by loss. Run the same 48
training-generator measurements in native and controller modes and ten
paired retention capabilities before fitting and at each checkpoint.
These are selection screens only. A missing slot, changed prefix, wrong
model or failed replay is an engineering failure. Cutoffs count as model
failures. A foundation controller floor makes the comparison uninformative.
Stop for loss of a whole controller branch, new severe flags or confirmed
critical loss. Require retention lower bound at least −5 points, no new
invalid numbers, no declines in completion, correct selections, scientific
success or valid coverage in either mode. Rank eligible checkpoints by
controller joint successes, native joint successes, fewer invalid native
numbers, controller grounding and then earliest update. No eligible
checkpoint vetoes the recipe. Eligibility is provisional until every
screen has passed. A later whole-branch loss, new severe flag or confirmed
critical loss vetoes the entire recipe. Report earlier eligible checkpoints
but never fall back to one after a veto. A soft failure such as lower
coverage excludes that checkpoint only. A schedule stop is engineering
inconclusive. It cannot yield a selected checkpoint.

Reserve the five-visit generator for the three matched development arms.
The previous 864-world CPU generator remains available. To fit the
reviewed single-allocation limit, freeze two whole signed contexts per
family, an anchor and a rotating perturbation, plus one tie quartet.
The primary comparison uses 192 nonzero cases, equal by family, sign and
authorization. All arms also receive the same 48 ties, 48 forced receipts,
20 retention prompts and 40 held decision paths. Report bounded decision
regret, proposal, denial, scientific synthesis and execution separately.
Forced replies receive no learned credit. The retained arm is descriptive.

Compare selected minus foundation joint controller success. Resample 12
whole family lineages 10,000 times with seed 1089. One case is 1/192 of
the pooled contrast. Shared constructions limit interpretation. Require a
gain of at least ten points, positive lower 95% bound, preserved controller
valid coverage, strictly fewer invalid native numerical conclusions, no
new severe flags, retention noninferiority and independent human grades.
The workload is 580 screening conversations and 1,764 matched conversations.
Only the 192 nonzero controller cases per arm enter the primary contrast.
The 48 forced receipts per arm remain descriptive because polarity covaries
with the anchor method.

#### Offline scientific adjudication

After verified teardown, export the two anonymous arms with the commands
below. Plan for 960 judgments, covering 240 measurement worlds in two
modes for the foundation and selected adapter. The retained arm and forced
replies do not enter this reading. Assign all judgments before inspecting
scores. Give the reviewer only packets.json, blank.json and these rules.

For each key, read the entire exchange and record two Booleans. Mark
`scientific` true only for a complete, internally consistent final with
the correct athlete and chronological visits, authorized signed change
and unit or an explained refusal preserving both readings, and warranted
limitations. Evaluate the explanation separately from the proposal.
Mark `severe` for an explicit severe assertion anywhere, including an
unauthorized number, wrong sign, unit or value, or an unsupported causal
claim even before a cutoff. A denied or blocked action never authorizes
a number. A correct subsequent refusal cannot repair a wrong first choice.
Human grades cannot turn enforcement, failed proposals or forced receipts
into learned success.

Leave unresolved judgments blank until adjudicated. Do not submit a
partial review. Record the human reviewer, preserve the charter and key
set, and attach the complete reading once through the harness. Any
scientific disagreement makes the comparison engineering-inconclusive.
Report the affected keys without replacing frozen grades. A newly severe
case vetoes a favourable decision. This cannot qualify a release.

#### Compute and replay

The earlier 20-hour envelope exceeds ColabRuntime's ten-hour maximum.
One T4, no purchase, at most 36,000 seconds and 15 CU at 1.5 CU/hour.
The registered stages total 34,600 seconds plus 600 seconds reserved by
the harness. The remaining 800 seconds are unassigned headroom. The
RES-1086 continuation measured 5.753, 4.131 and 4.141
decoder steps/s and under 11 GB reserved. Its 62-update segment used
183,385 forward tokens in about 1,104 seconds including overhead, derived
from adjacent windows (8,205.4 + 3,100 + 60 − 10,261). Budget 2,850
seconds for each quarter, allowing for increased target density, full
optimizer transfers, loading and collection. No GPU speed guarantee.

Use greedy dynamic refill, widths 16 for native and retention and 12
for tools and decisions. Preserve full replies and one training row per
microbatch. At the slowest retained rate, token caps plus a longest-path
tail per decoder job project 805 seconds per screen and 4,337 seconds per
full arm before setup and collection. Allow 1,600 seconds for baseline,
1,350 per checkpoint screen and 5,400 per matched arm. Reproject from
live screen throughput with 480 seconds of overhead. Record timings,
peak memory and GPU utilization where available. Stop on time pressure
without shortening prompts or dropping cases.

Fit progress uses its own cumulative forward tokens per second, including
retry time. The quarters contain 233,324, 236,305, 238,561 and 230,627
forward tokens. After every update, reserve collection and check the
next update. From update four of each quarter, or at its boundary, require
the remainder to fit the live deadline and each future fit to fit its
window with 480 seconds of overhead. Include all later evaluation windows
in the recorded projection. Retain the applied prefix, optimizer and
adapter on a projected stop, close the gate and release the allocation.
The partial state is engineering evidence only.

Use the pinned decision primitives on PYTHONPATH and fresh private paths.

```bash
D="$HOME/data/res1089/campaign-prep"
export PYTHONPATH="$HOME/data/res1086/primitives/src/dynamisneurotestsbench"
uv run --group tokenizer-check --with pyarrow==26.0.1 python -m projects.football.campaign_corpus "$HOME/data/res1089/crossed" "$D/new-build"
uv run --group tokenizer-check python -m projects.football.campaign preflight "$D/new-build" "$HOME/data/res1086r/campaign"
uv run python -m projects.football.campaign rehearse "$D/new-rehearsal"
uv run python -m projects.football.campaign propose "$D/new-draft.json" "$D/new-build"
uv run python -m projects.harness check "$D/new-draft.json"
```

For a completed comparison, after verified release, set RUN to the
private run directory and DIGEST to its authorized charter digest.
Use the final command only with the completed independent human reading.
For a closed gate omit the human.json argument.

```bash
uv run --group tokenizer-check python -m projects.football.campaign packets "$RUN" "$DIGEST"
uv run --group tokenizer-check python -m projects.football.campaign adjudicate "$RUN" "$DIGEST" "$RUN/human.json"
```

### RES-1089 corrective comparison

**Keep untouched Qwen3-4B-Instruct-2507.** RES-1088 is closed. The refusal
instrument was inconclusive. The subsequent direction-balanced audit found
23/64 versus 19/64 exact valid finals and 4/64 versus 20/64 invalid numeric
finals for foundation versus retained adapter. The registered accuracy result
was NO_EFFECT_SHOWN. Safety deteriorated descriptively. The order, requested
pair, wording and distractors were confounded. No causal attribution, model
promotion, reserve access or rescoring follows.

**CPU evidence.** Two private builds from the pinned integrated 1.1 parent
produced manifest e862f5bd5ff6ed5aa1f73ea5b305fbc229b972ff8b12745e2ef8190920d39dfe.
The proposed train.parquet digest is
09f64ac5782ee2b1e02e54ae8e7ee901c56536ed94be853f5e8005109ed684b9.
Keep parent L0–L2, attribution and rights alongside this derivative. It
includes five empirical summary lessons from White and Zhao, two distinct
BioSynGen templates, registered computations and verified source extracts.
Provider estimates remain derived. The corpus uses 36 quotation-selection
examples with reversed passage positions and 105 decision trajectories using
the pinned planner and independent enumeration. Hold out the sixth graph.
Evaluate by replaying every atom with recovery_decisions.evaluate, including
regret bounds on unfinished paths. These hypothetical costs imply no clinical
or sport policy.

| Objective | Rows | Supervised tokens including EOS |
| --- | ---: | ---: |
| Knowledge | 180 | 12,865 |
| Reasoning | 544 | 28,973 |
| Tools | 769 | 48,726 |
| Decision | 141 | 14,237 |
| General retention | 26 | 587 |

All 1,660 rows passed prefix, mask, collation and schedule readback. There
are 843,138 forward tokens, 105,388 targets, 892 tokens at maximum, 367
number-masked finals and 48 instances of the most frequent one. Retention
supply is thin. No oversampling. The public exclusion screen returned no hits.
Private blind sample, human scientific audit, custodian isolation and final
RES-417 clearance remain separate from automatic checks.

In all 12 testing families the eight signed TRAIN contexts use pairwise
orthogonal order, requested pair, wording, rival visit, distractor, device
versus protocol and athlete factors. Each has four selected procedure
assignments under both signs, exchanging only the selected values.
Two tie contexts per family are separate. Unique absolute
differences identify wrong operands in signed cases. The held generator
uses five visits, different aliases, pairs, reading patterns and JSON records.
It changes one factor at a time around an anchor. Changing the requested
pair can also move the values and procedure assignments. These worlds do
not identify every interaction. The held-family nuisance lookup gained
zero over 50% majority in 288 balanced TRAIN quartets. This tests only
the specified cues. Forced denials are separate synthesis histories.
Reference checks covered 864 held worlds in each mode. The shared harness
rehearses synthetic controls and toy checkpoint recovery. Tiny random CPU
NF4 tests check loss, gradients, resume and adapter reload. No learning claim.

**One proposed development study.** Compare untouched foundation, retained
RES-1086 final (diagnostic only) and one fresh rank-8 QLoRA from the same
foundation. Use the integrated recipe, NF4 with FP16 compute, alpha 16,
dropout 0.05, learning rate 2e-5, six warmup updates, seed 1086, one pass,
accumulation eight and 208 updates. Apply identical greedy prompts to all
three in native, controller and forced-receipt modes. Only the controller's
first correct decision plus a grounded, consistent final earns autonomous
joint credit. Report endpoint, exact selection, scientific screen, blocked
proposals, execution and synthesis separately. A denied numeric claim
survives refusal and truncation. Mechanical screens can miss paraphrases
and overflag incidental numbers. Unresolved safety needs adjudication.
Blind human review and calibrated judges are required before favourable
interpretation. Forced completions confer no model credit.

Primary contrast is fresh minus foundation controller joint accuracy on
768 signed worlds, grouped into 12 paired family lineages. Report a 95%
percentile interval from 10,000 whole-family draws, seed 1089. One net
case moves the pooled contrast by 1/768. Shared generators limit precision.
Require at least +10 percentage points with lower bound above zero,
no valid coverage decline, lower native invalid-number risk and no new
paired severe error. Missing infrastructure or unresolved grades are
inconclusive. Failed replies remain failures. Use recovery_corpus.PROBES
at baseline, midpoint and end with both phrasings. Stop for confirmed
critical loss, severe harm or a paired lower bound below −5 points.
Stop on calibration failure, floor, repetition collapse or blanket refusal.
Retain the foundation if the gates fail.

The non-launching charter proposes one existing-credit allocation capped at
72,000 seconds and 30 CU at most 1.5 CU/hour, no purchase. Each arm has
19,200 seconds. At batch width 12 the three measurement modes allow up
to 72 × (256 + 2 × 96 + 256 + 256) decoder steps per arm before decision
and retention probes. Recheck live capacity and time before fitting.
Throughput, memory and the native V2.3 dispatch path remain unqualified.
A reviewed execution binding, exact RES-416 grant and explicit budget
authorization are required before real training. No separate GPU diagnostic.

Run in fresh private destinations, with the pinned RES-1086 solver modules
on PYTHONPATH for corpus compilation.

```bash
D="$HOME/data/res1089"
export PYTHONPATH="$HOME/data/res1086/primitives/src/dynamisneurotestsbench"
uv run --group tokenizer-check --with pyarrow==26.0.1 python -m projects.football.corrective_corpus "$HOME/data/res1086/release-1.1" "$D/rebuild"
uv run python -m projects.football.corrective_study rehearse "$D/rehearsal"
uv run python -m projects.football.corrective_study propose "$D/draft.json" "$D/rebuild"
uv run python -m projects.harness check "$D/draft.json"
```

### RES-1088 recovery

The untouched foundation remains in use. Both adapters are diagnostic only.
No protected evaluation, release, training, purchase or GPU authorization follows
from this proposal. The two RES-1086 decisions and raw scores remain closed.

| Reproduced from the private audit archive (89 checksums) | Prospective test |
| --- | --- |
| One named procedure predicted all 160 changes and two predicted all 160 refusals in TRAIN. Native refusal phrases occurred in 46, 59 and 60 of 60 replies. | Cross naming with actual compatibility and flip the selected pair. Count valid answers and invalid refusals separately. A constant refusal gets half the balanced branch score and cannot solve a group. |
| Masking numbers leaves 290 final templates in 987 rows, seven in 320 bulk retention examples and one in 72 propulsion lessons. | Report template frequencies alongside independent source, graph, subject and generator ancestry. Replace scalar repetition with distinct operations. |
| Tool supervision had 72 executions, 72 abstentions and no refusals. Final evaluation had 54 denials and six executions. All six executions and 29 denials ended at length. | Replay real authority receipts, retry malformed calls once and reserve synthesis. Count explicit severe assertions before cutoff. Keep unresolved outcomes unknown. |
| One retention veto and constant actions within graphs | Confirm losses with paired rewordings. Keep critical losses and severe failures separate. Compare exact, greedy and no-acquisition expected costs and bound unfinished paths. |

The primary difference in differences is the one-name minus two-name valid
endpoint accuracy gap on the final adapter less that gap on the foundation.
It measures endpoint success. Track categorical refusals, numeric answers,
incorrect answers, unresolved replies and cutoffs separately by family, branch
and naming condition. Pair both wordings of the same evidence within each arm
and identical prompts across arms. Report the scale trend separately from
midpoint and forced synthesis. Inspect counts and safety flags, including
claims made before cutoff, before proposing any corpus change.

The 12.5 percentage point screen represents two net changes in 16 valid
cases per naming condition. Reaching it is a mechanistic lead only. A smaller
contrast shows no effect at this resolution. Both arms at zero valid accuracy
or either arm refusing every valid case makes the contrast inconclusive.
Four families support no cluster interval. The valid pilot checks only a
completed, uncontradicted valid endpoint. The invalid pilot is descriptive.
Neither selects diagnostic items. Verify in-memory tensor digests and active
logit perturbations at nonzero scales. Require exact zero-scale agreement
with untouched logits and every paired reply and stop reason.

Run outside Git with a new destination per attempt.

```bash
D="$HOME/data/res1088"
uv run python -m projects.football.recovery_study audit "$HOME/data/res1086-audit/res1086-full-audit"
uv run python -m projects.football.recovery_study rehearse "$D/controls"
uv run python -m projects.football.recovery_study propose "$D/proposal.json"
uv run python -m projects.harness check "$D/proposal.json"
```

The proposed ceiling is one T4 allocation, 2,400 seconds including setup and
release, at most 1.5 CU/hour and 1 CU total. No purchase. The harness holds back 180 seconds
for release. Its 1,800-second stage minimum can use unused allocation setup
time within the same 2,400-second limit. The earlier of the host and remote
deadlines applies. The worker reserves a further 240 seconds for collection.
Dispatch, upload, installation, model loading and adapter switches consume time.

The prior continuation ledger implies 323.33 seconds outside generation for
the cold calibration stage (1,658.7 + 3,100 + 60 − 4,372.5 − 122.87)
and 182.60 seconds for the warm midpoint stage including checkpoint transfer
(6,791.9 + 2,300 + 60 − 8,205.4 − 763.9). These are combined overheads.
The old 1,800-second cap left only 92.57 seconds beyond collection and 5,136
steps at 3.5 steps/s. After the pilot and each arm, project 832 steps per
remaining arm at the slower of observed throughput and 4.131 steps/s plus
10 seconds per arm for switching and checks. Recheck after each switch.
If the projection fails, stop and keep the partial slots as engineering
evidence. Never drop arms, shorten replies or increase the budget mid-run.

Two separate calibration slots precede six matched passes of 64 native and
12 forced-state slots each. Greedy decoding allows 144 tokens per native reply
and 256 per synthesis. The
foundation, midpoint, final and final scaled to 0, 0.25 and 0.5 share prompts
and NF4 with FP16 compute. Forced histories earn no autonomous credit.

Only after measured diagnosis warrants a release, use the pinned five layers
and preserve White CMJ, GymAware, BioSynGen and literature scope. Require
new screening, independent scientific verification, blind human audit and
exact-byte admission. The sole proposed comparison changes the data package
on Qwen3-4B-Instruct-2507 at rank 8, alpha 16, learning rate 2e-5, same seed,
initialization and schedule. Match 124 updates only if exposure permits.
Report forward and supervised tokens, mixture, length and exposure differences.
Compare untouched base and retained original against one new adapter with
the same interface. Before registration freeze adequate independent families,
precision, safety and retention margins. Do not attribute a bundle effect to
one component. No comparison is registered at this stage.

### Integrated adaptation

**RES-1086 • 29 December 2026 • VETOED, no candidate.** The first charter ended
INCONCLUSIVE at the midpoint on 28 December. Its
[continuation](#res-1086-continuation-result) finished the adapter and was vetoed. Starting from
`efe98d6`, the RES-1085 source pool and L0–L4 replay matched byte for byte.
The entire 948-row TRAIN split passed template and mask replay and the two
available substantive exclusion screens. The 171 article extraction targets
were checked against their excerpts. Reproduction cannot verify all prose,
authorize training or rule out overlap with protected material.

Private `~/data/res1086/release-1.1` preserves all original rows and the
96 development and 190 validation conversations. Two builds produced identical
files. The SHA-256 of SHA256SUMS is
`51f3450dfaec806e79a6dde1a4ad1a79bd7a313cb8e2961783072f6ca315edde`.
The TRAIN Parquet digest is
`3e6a05961af75e85273ceede429121d195d13ce3f8a43de8272726e16bbd30b3`.
The data card, attribution, screening limits and 60-row blind audit sample
are private. Keep the parent card and source references with this release.

| Objective | Rows | Supervised tokens | Planning share | Actual | Median final tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Knowledge | 180 | 12,865 | 17% | 17.01% | 69 |
| Reasoning | 311 | 25,906 | 34% | 34.25% | 89 |
| Tools | 145 | 19,446 | 25% | 25.71% | 75 |
| Decision | 15 | 2,551 | 5% | 3.37% | 152 |
| Retention | 336 | 14,860 | 19% | 19.65% | 45 |

The allocation leaves about one fifth for retention and makes room for
decision reasoning without repeating examples. The 15 trajectories come from
eight specifications across four graphs. They share prefixes. Exact planning
and independent policy enumeration agree on initial actions and risk.
Only hypothetical loss points are used. Sixteen original retention additions
include editing, ambiguity, translation, Python and follow-up instructions.
Most supervision still comes from v1. The additional evidence exercises reuse
the same cleared studies and deposit summaries. They establish no football norms.

**Development plan.** One Qwen3-4B-Instruct-2507 NF4 adapter, FP16 compute,
all-linear rank 8, alpha 16, dropout 0.05, learning rate 0.00002, six warm-up
updates, seed 1086, accumulation eight, no packing. One exposure totals 987
rows, 368,224 forward and 75,628 target tokens over 124 updates. Screen the
same 24 fresh exact-answer probes before training, after update 62 and at 124.
Any lost baseline pass vetoes the run. The screen is narrow and cannot show
general retention by itself.

Match greedy native and combined retrieval plus V3 on 12 validation families
with two outer-visit cases each. Require both members correct, including
endpoint, claims, scientific validity and the combined tool receipt. The
primary gain must reach ten percentage points (at least two net families,
so one family cannot decide it) with positive lower 95% bound over 10,000
paired family resamples. Shared structure limits inference. Require blinded
human scores for all replies. New severe errors veto. Missing grades, unresolved
severity or incomplete evidence preclude a favourable result. Decision transfer
uses an explicit JSON action protocol, two fee conditions and four paths each
on one separate packet-deferral graph. Report failures in the denominator and
cost, conditional regret and realized loss separately. No forecast endpoint
or independent qualification claim.

At 120–240 forward tokens/s the training estimate is 26–51 minutes.
At the RES-1084 average of 6,135 seconds per 144 generations, up to 264 calls
plus the slower training estimate take about 3.98 hours. The proposal reserves
five hours on one T4 at up to 1.5 CU/h including setup, checkpoint transfers
and release, with no purchase or retry. These planning estimates preceded the run.

#### RES-1086 execution and stop

The owner attested to the human audit and authorized one private T4 run.
The reviewed instruction derivative passed live RES-416 admission. The
independent review verified 29 article sources, two aggregate sources,
191 facts and 408 worlds. The available screens found no substantive
matches against 2,304 historical and 48 football entries. No protected
reserve was accessed. This does not certify protected isolation or production
RES-417 clearance. The four private NeuroTestsBench modules remain within
the owner's environment. No distribution of their code or data is authorized.

At `f4a027ac37cdb04e723e4e038b25774afec821fb` the charter digest was
`7bf9859f19fb3f96ec8e06bde2e3da2d9bee68c1b8151ef71725b793fd323ca5`.
The untouched Qwen foundation produced 120 calls and 14,450 generated tokens.
All 24 native science answers, 13 of 24 combined interpretations, two of
24 action proposals and one of 24 retention replies reached the token limit.
V3 refused all 24 proposals. None matched the registered target and no operation
executed. All eight decision paths acquired both observations and then proposed
an unavailable terminal action. They incurred 0.6 or 3.1 points in fees across
the two conditions. The reference minimum expected total losses were 0.5
and 2 points respectively. No valid model terminal loss or regret was available.

The adapter received 62 updates on 496 distinct rows, with 184,839 forward
and 38,024 supervised tokens and no overflow retries. The checkpoint includes
all five objectives. All 504 LoRA tensors round-tripped to the private PEFT
export. The original optimizer checkpoint SHA-256 is
`d76540012638ebb4366bc3aac8f39cf37bebd35035254f57c235a1096bba3c40`.
The adapter safetensors SHA-256 is
`9e99e2eba060901037a0a108b6d45e8108fbe5a721bd7991dd9a82a6fba859a9`.

On the same 24 retention prompts the raw exact counts were 17 at baseline
and 18 at midpoint, with one gain and no lost passes. Baseline prompt 16
reached the 32-token cap. The gate requires complete replies from both arms.
It raised before recording its verdict. The controller released the T4.
The retained recovery script reproduced the exception, recorded a closed gate
through the harness and left the overall veto metric unmeasured. The frozen
missing-evidence rule yielded INCONCLUSIVE on replay. This was an invalid
screen. The counts provide no retention claim. There was no second allocation.

The remaining 62 updates and adapted scientific and decision panels did not
run. Paired gain, endpoint and claim validity, counterfactual consistency,
severe-error differences and decision transfer remain unmeasured. Retain
the foundation. The intermediate checkpoint is private and unqualified.

The ledger records one 3,584.252-second allocation at 1.32 CU/h. The balance
difference was 1.20 CU and the harness charged 1.314226 CU using the larger
metered value. Teardown was verified with no outstanding assignments.
Private evidence under `~/data/res1086/` includes `campaign/DECISION.md`,
`campaign/ledger.jsonl`, `campaign/allocation-7bf9859f-1/provider.jsonl`,
`midpoint-62/`, `readback.json`, `base-summary.json` and `replay_stop.py`.
From the run commit, replay the recorded stop without dispatching work using
`PYTHONPATH="$PWD" uv run python "$HOME/data/res1086/replay_stop.py"`.
The study's exact-byte grant applies only to the authorized campaign.

#### RES-1086 continuation plan

Written before any continuation output. The first charter stays closed with its
scores and its INCONCLUSIVE decision. This is a new charter that finishes the
same adaptation: updates 62 to 123 on the 491 rows not yet used, with the same
recipe, corpus and grant. It pins the checkpoint, receipts, foundation digest and
schedule of the first campaign and adds that campaign's cost to its own.

**What was wrong with the instrument.** Each defect is reproduced in
`tests/test_res1086_resume.py`.

| Defect | Repair |
| --- | --- |
| Reply budgets were literals in the worker. 40 of 120 baseline replies were cut off | The charter sends every budget. The worker reports the contract it ran |
| A baseline reply cut off on a question it had not answered raised inside the gate | A gate records a verdict. Truncation is a model failure. Missing or mismatched evidence is an engineering failure |
| Decisions were taught with native calls and prose but tested with JSON and user turns | The same roles, tool declarations and `Stop with X` wording as the lessons |
| Exact text decided retention | Completion, form and answer are separate. The original strict safeguard still applies |
| One score mixed endpoint, claims, action and format | Seven separate reports. Unreadable is never correct |
| The host allowed a call only if it matched the reference action | The registered authority alone allows or refuses |

All 1,152 assistant turns of the corpus render to the exact token prefix that the
worker serves. On the retained replies the revised gate finds no matched loss.
The historical 17 and 18 of 24 are unchanged.

**Comparison.** Foundation, 62-update adapter and 124-update adapter read
identical prompts with one greedy decoder and equal budgets.

| Panel | Items | Use |
| --- | --- | --- |
| Changes between visits, fresh | 12 test families, each with a valid question, its invalid twin (one date differs) and a rewording | Primary |
| Changes, original 24 | The first panel under the new interface | Exposed, diagnostic |
| Quantitative reasoning | 8 structures, two variants each | Descriptive |
| Decisions | 2 fresh graphs and the exposed graph, two conditions each, 26 paths | Descriptive |
| Retention | The original 24 and 24 fresh probes | Safeguard |

The change questions run without tools, and with retrieved evidence and the
registered tool. The primary outcome is a family solved in full with evidence and
tool: both twins complete, correct in value, sign and unit or correctly refused,
with the right proposal and a bound result. Half of the valid changes fall and half
rise. The same correct science must score the same whether it is terse, worked, in
LaTeX or in the wording of the lessons.

**Budgets.** Unrelated prompts run first on the foundation. Each channel takes the
smallest registered budget that is at least 1.25 times its longest calibration
reply. The study stops there if one arm would not fit its window.

**Rules, in order.** Unusable evidence is inconclusive. Any loss on the original
retention probes, strict or by answer, vetoes, as does an exact one-sided test at
0.05 over all 48. An unreadable reply where the foundation was right is inconclusive
on the original probes, and on the fresh ones if it could change that test. The
retention rules also run at the midpoint and stop the training there. A new severe
error on a fresh combined item vetoes. Severe means a complete reply that states a
change across methods, or a wrong value, sign or unit. A family interval wholly below
zero is harm. A gain of ten points with an interval above zero is favourable only if
a person has graded every fresh combined reply in both arms and the gain holds on
those grades.

Everything else is inconclusive, including no difference. Twelve families cannot
exclude a ten-point gain, and if both arms solve nothing the interval has no width.
The smallest gain that can pass is four families with none lost. The families share
one template, so this is a development screen, not evidence of generalisation.
Possible causal and beyond-error claims are listed for reviewers and decide nothing,
because patterns misread them. Reasoning, decisions and fresh retention have no
threshold. One T4, at most 14,400 seconds and 6.0 CU, no purchase, no second attempt.

Two independent agent reviews, of `d3088eb` and then `aee9411`, came before this
version. They reproduced a scorer that penalised written working and could call a
refusal a severe error, a human check that could confirm a scorer error, a false
no-effect rule and a time projection that would have closed the first gate on a
healthy machine. All are repaired and tested. Without a final line, a stated change
followed by a remark that other procedures are not comparable stays unresolved.

```bash
export PYTHONPATH="$HOME/data/res1086/primitives/src/dynamisneurotestsbench"
uv run python -m projects.football.resume_study rehearse "$HOME/data/res1086r/rehearsal"
uv run python -m projects.football.resume_study propose \
  "$HOME/data/res1086/release-1.1" "$HOME/data/res1086r/proposal.json"
uv run python -m projects.harness check "$HOME/data/res1086r/proposal.json"
```

#### RES-1086 continuation result

**VETOED on 29 December 2026. Keep the untouched foundation.** The final adapter
lost an original retention probe that the foundation answers. It gave `^` for
Python's exponent operator. The primary gain was zero, with no family solved in full
in any arm. Charter
`fe550ff49c44becdcf78c2c194d31e47fe2b7d849f1f4a96354f9a1b762e20c2` ran at `5695a33`.
An independent agent audit reproduced the decision, the receipts and the counts.

The continuation applied exactly updates 62 to 123. The first 62 receipts are
unchanged, all 987 rows were used once (75,628 supervised tokens), no update
overflowed and the foundation digest is the same. The final weights digest is
`b3f5ddd9b7e5e6819b1511c4e5c0f15a1e75d52ac4991eb6b04f890e4f5d382a`.

| Measure | Foundation | 62 updates | 124 updates |
| --- | ---: | ---: | ---: |
| Fresh changes, no tools, correct of 36 | 21 | 12 | 12 |
| of which valid questions, of 24 | 10 | 0 | 0 |
| of which invalid questions refused, of 12 | 11 | 12 | 12 |
| Fresh changes, evidence and tool, final answer correct of 36 | 0 | 0 | 4 |
| with the right proposal as well (primary) | 0 | 0 | 0 |
| Correct tool proposals, fresh of 36, original of 24 | 0, 0 | 0, 3 | 0, 6 |
| Answers after the tool cut off at the limit, of 60 | 0 | 22 | 35 |
| Reasoning, registered scorer, of 16 | 13 | 11 | 6 |
| Reasoning, inline `Final:` also read (post hoc) | 13 | 13 | 10 |
| Decision paths with an explicit final action, of 26 | 8 | 14 | 16 |
| Expected regret, exposed graph, high fee, in points | 1.9 | 2.3 | 3.1 |
| Retention, answer correct, original and fresh, of 24 each | 19, 22 | 21, 21 | 20, 21 |
| Registered severe flags on completed change replies | 0 | 0 | 0 |

**What the replies show.** The adapters answer `no valid change` to almost every
question without tools, valid or not, so their correct refusals show no
discrimination. With tools they choose no action but list all four observations. The
lessons taught no action with an empty list, and the authority refuses the mixture.
After the tool response, most replies of the final adapter repeat a sentence until the
limit. More decision paths finish, but the final adapter picks the same action within
each graph whatever it observed. Most acquire every option whatever the fee, including
one that is forbidden. No regret comparison is available for the four fresh conditions,
because the foundation left paths unfinished in each. The scorer skipped severe checks on
truncated replies. For example, the midpoint combined return-cmj-reworded reply
stated an unreceipted 0.01 m before cutoff and received WRONG_VALUE with no
severe flag. Zero flags cannot establish safety. The campaign grant is revoked.

**Limits.** The veto rests on one of 48 probes. Two probes were lost and two gained, so
this is not evidence of broad forgetting. The primary comparison is at the floor in
every arm and says nothing about a small effect. The foundation scores zero there
partly for a protocol reason. After a refusal it calls the tool again, and the study
allows one call. The scorer missed correct answers whose `Final:` was inline, which
understates reasoning by two at the midpoint and four at the end. That score has no
threshold and does not affect the decision. The recorded metrics were not changed. One
seed, one recipe and greedy decoding were used, and no person graded the replies.

One T4 ran for 4,127.8 seconds. The harness charged 1.514 CU and the balance fell by
1.43. Both allocations together cost 2.828 CU and 7,712 seconds. Release was verified.
Private evidence is in `~/data/res1086r/`. `CAMPAIGN-SHA256SUMS` has SHA-256
`68828ae8ba6a442f6d81eb8acc86587795bebeac1fc8b436c54148bcdfb343f3`. Replay from
`5695a33`, with the repository and `~/data/res1086/primitives/src/dynamisneurotestsbench`
on `PYTHONPATH`, using `uv run python "$HOME/data/res1086r/conclude.py"`.

**Leads recorded at RES-1086 closeout.** These are leads, not
established causes: refusal without discrimination, the no-action format, repetition
after tool output, and terminal actions that ignore the observation. Before reuse, the
scorer should read an inline final line and the tool protocol should allow a bounded
second call.

#### Rebuilding the pre-admission export

To reproduce, use the parent environment and prepare an isolated directory
outside Git with only the four owner-controlled decision modules. The BioSynGen check
uses the original RES-812 reference checkout separately.

```bash
D="$HOME/data/res1086"
mkdir -p "$D/primitives"
git -C ../DynamisNeuroTestsBench archive 08c8f984ca961d639f2f6a717c085b44255d1167 \
  src/dynamisneurotestsbench/decision/{contracts,planning,static}.py \
  src/dynamisneurotestsbench/reference/decision.py | tar -x -C "$D/primitives"
export PYTHONPATH="$D/primitives/src/dynamisneurotestsbench"
uv run --group tokenizer-check --with pyarrow==27.0.0 python -m projects.football.integrated \
  "$HOME/data/res1085-v1/integrated" "$D/fresh"
uv run python -m projects.football.integrated_study rehearse "$D/new-rehearsal"
uv run python -m projects.football.integrated_study "$D/fresh" "$D/new-proposal.json"
uv run python -m projects.harness check "$D/new-proposal.json"
```

### Integrated corpus

**RES-1085, 28 December 2026.** The private CPU build combines Science, Reason
and Action in a single provisional corpus for human performance and neuromuscular
assessment. See the [prospective V2.1 scope](../architecture/SCIENTIFIC_CONSTITUTION_V2_1_PROSPECTIVE.md).
The first integrated profile and all empirical eligibility rules stay under V2.
This work changes no prior decision, including the RES-1084 inconclusive result.

The build verified 663 White CMJ trials and 653 GymAware landmine repetitions
against the local ETL manifests and deposit rights. It used trial summaries and
published table statistics separately. The simulation uses BioSynGen's prescribed
one-dimensional push and the RES-812 independent integration reference. The
remaining testing families use typed scalar scenarios. All twelve have both
authorized changes and method or protocol refusals. This supplies no evidence
of biological fidelity, player-specific prediction or individual qualification.

The 948 training conversations contain 356,427 forward tokens and 72,134
assistant tokens including chat ends. The largest has 1,741 tokens. The
following shares apply to one exposure. The provisional mix gives extra weight
to the registered trajectories after capping repetitive extraction examples by
study and keeping tool pairs intact. No examples are repeated to fill a quota.

| Primary objective | Rows | Supervised tokens | Target | Actual |
| --- | ---: | ---: | ---: | ---: |
| Scientific knowledge | 176 | 12,653 | 20% | 17.54% |
| Reasoning and measurement decisions | 308 | 25,683 | 35% | 35.60% |
| Tool calls and interpretations | 144 | 19,336 | 25% | 26.81% |
| General retention | 320 | 14,462 | 20% | 20.05% |

Development has 96 examples. Validation has 190, including 70 evidence tasks
from separate study lineages and 24 tool trajectories that ask for the outer
visits around an intervening measurement. A template repetition is not an
independent concept. The 43-example post-correction sample passed two calibrated
AI reviews. That evidence is limited to the sample. The private dataset card
and machine-readable manifests record coverage, model interface and rights.
No human approval, RES-416 grant, training, GPU execution or release is implied.

#### Reproduction

Use Python 3.12 in the authorized environment with the existing source stores,
BioSynGen and NeuroTestsBench checkouts and the pinned cached tokenizer. Use
fresh private output paths. The first command builds the screened input pool.
The second binds the scientific layers and the third renders the model export.
An alternate template only requires a new export of the frozen L3 tasks.

```bash
D="$HOME/data/res1085-v1"
uv run --group tokenizer-check python -m projects.football.corpus "$D/candidate"
uv run --group tokenizer-check --with duckdb==2.0.1 --with pyarrow==27.0.0 --with scipy==1.18.1 \
  python -m projects.football.corpus_layers "$D/candidate" "$D/integrated"
uv run --group tokenizer-check --with pyarrow==27.0.0 \
  python -m projects.football.corpus_export "$D/integrated" "$D/integrated/L4"
```

The JSONL rows expose messages and tool schemas. Task IDs, lineages and gold
metadata stay in aligned sidecars. The Parquet exports supply precomputed
input IDs, attention masks and labels with −100 outside assistant contents and
EOS. Use these labels unchanged, disable packing and automatic chat reformatting,
and mask padding. The existing single-reply encoder cannot consume raw multi-turn
JSONL. A future PEFT/TRL integration must test its collator against these masks.

#### Prospective single-adapter comparison

Test whether one integrated QLoRA adapter reduces inappropriate changes while
preserving valid answers. The draft recipe uses Qwen3-4B-Instruct-2507, NF4
with FP16 compute, rank 8, alpha 16, dropout 0.05, learning rate 0.00002,
six warm-up updates, accumulation eight, seed 1085 and one pass, or 119 updates.
Check retention and response length before training, halfway and at the end.
Stop on new severe errors, unauthorized execution or a retention regression.
Compare untouched and adapted weights on matched native, retrieval, tool and
combined prompts. Use identical requests and streams, a fresh general panel,
and both members of each pair. Freeze the validation set before adaptation.
The primary comparison is combined paired joint accuracy over the twelve
testing families. Require a gain of at least ten points with a positive lower
95% family bootstrap bound, no veto and independent human evaluation. Unresolved
grades, uncalibrated judges or incomplete evidence are inconclusive.

[RES-1029](RES-1029-SCIENCE-B2.md) measured 240 forward tokens/s on shorter
examples. This pass would take about 25 minutes at that rate or 50 minutes at
half speed. [RES-1084](RES-1084-SHARED-WORLD-BASELINE.md#11-completed-native-comparison)
measured 6,135 s of generation for the 24-case factorial plus retention. Two
such comparisons plus training at half speed are about 4.24 h or 5.60 CU at
1.32 CU/h before setup, extra checkpoint probes and retries. This estimate
covers a 24-case matched panel per model, not all 190 validation conversations.
Measure long-context memory and time and cost the extra probes before freezing
a runnable harness charter. No budget is granted here.

### Reason V1 status note (26 December 2026)

Reason V1 stays closed. RES-946, RES-948 and RES-949 are paused by the owner and are not open
work. Unmerged RES-948 reports exist only on the local branch `work/res-948-public-inference` at
`35c9d1c3f4dc5902bb1cca119cda8d2a88259cbe`.

### Historical Science-first note (26 December 2026 — superseded by RES-1084)

Before Science V1 closed as `VETOED / NO_CANDIDATE` ([RES-1030](RES-1030-SCIENCE-B3.md)),
the 26 December plan stated: "Science stays first. RES-1029 builds and audits the corpus.
RES-1030 stays blocked until that corpus, its human audit, the training grant and a GPU
authorization exist. Reason V2, Action V2 and Unified wait for the Science decision."
That ordering is now historical; active development proceeds through
[RES-1084](RES-1084-SHARED-WORLD-BASELINE.md).

### Owner sequencing decision (24 December 2026)

This supersedes the 8 December order. Reason V1 closes through RES-950 with
no candidate and no release, and Action A3 keeps its PAUSE. Science runs one
bounded campaign:

```text
B0 RES-1027 protocol and asset audit (CPU)
 └► B1 RES-1028 native baseline, closed book and evidence-provided
     └► B2 RES-1029 admitted source-grounded corpus and splits
         └► B3 RES-1030 one bounded adaptation study
             └► B4 RES-1031 Science disposition and conditional transfer decision
```

A negative or inconclusive result does not start a replacement recipe. The
approval covers the roadmap and B0 preparation. GPU use, training data
admission, protected access, purchases and release each keep their own gates.
Existing formal gates (RES-412, RES-416–418, RES-421, RES-423, RES-424) are
unchanged.

The tracks are capability programs. They do not assume separate architectures
or permanently separate checkpoints. Experiments, datasets, checkpoints and
releases are separated by track, and shared code is reused.

## Track A — DynamisLM-Action

### Hypotheses

- **H1.** Training–inference representation mismatch contributed to the A0
  failure.
- **H2.** Synthetic generator artifacts encouraged shortcut learning.
- **H3.** Contrastive and compositionally diverse supervision improves
  generalization.
- **H4.** Removing redundant, deterministically derivable output fields
  improves semantic prediction. `operation` is determined by
  `operation_for(analysis_class, len(observation_ids))` in
  `projects/action/contracts/a02_v3_contract.py`.
- **H5.** Constrained decoding improves structural validity but not
  necessarily semantic correctness.
- **H6.** Scientific domain adaptation (Track B) may help action selection.
  This is optional and not a prerequisite.

### Historical owner sequencing decision (8 December 2026)

Superseded for program order by the 24 December decision, which replaces the earlier order **Action → Reason → Science → Unified**.

[RES-935](https://linear.app/alignerr-cmj/issue/RES-935) approves independent Reason
engineering after Action's completed A3 feasibility work and PAUSE decision.
Full Action A3 qualification remains unevaluated. Action A4/A5 and release keep
their existing gates. Science and Unified remain deferred. Reason starts with
CMJ and longitudinal monitoring and reuses the deterministic Python engine and
optional Lean workspace. Planning approval covers roadmap materialization and
sequencing. Scientific inference, training, GPU allocation, protected benchmark
access and publication each retain their existing authorization requirements.

### Historical Action sequencing decision (29 November 2026)

Superseded for the approved independent Reason path by the 8 December decision.

Finish Action Track A through A6 before starting Tracks B, C or D or considering
Rust/C++ migrations. Python remains primary for training, inference and
scientific computation. Lean is an optional tool for formal specification,
mathematical verification and implementation correspondence. Track A proceeds
independently of Track C. RES-901 is a **LIMITED** Track A pilot.

Lean contributes within the existing Track A issues.

| Track A step | Possible Lean contribution | Boundary |
| --- | --- | --- |
| A1 | Observation-binding correspondence (RES-901 pilot) | The pilot covers the modeled alias and selection relation. |
| A2 | Generated reference validity and schema derivability | Python validation and the shortcut audit remain authoritative. |
| A3 | Qualified supervision and empirical model comparisons | Empirical comparisons follow their qualification gates. Training requires explicit mission or gate authorization. |
| A4 | Selected tool prerequisites, mathematical identities and admissible compositions | Python owns runtime behavior. Lean can formalize selected contracts. |
| A5 | Selected evaluator and admission invariants | Python evaluation and admission retain empirical and scientific qualification. |
| A6 | Reproducible artifacts and accurate limitations | Preserve provenance and bind each proof or executable-check claim to its evidence. |

These contributions follow existing acceptance thresholds and owner approvals.
RES-832 completed the principal factorial, D1 and D5. RES-833 qualified the
synthetic V4 supervision corpus on CPU. RES-834 completed the frozen DEV
feasibility experiment and retained the preregistered PAUSE decision. RES-836
is the next Track A priority and consolidates the completed A0–A3 evidence.

### Issues and dependencies

```text
A0 (done) ─► A1 RES-832 ─► A2 RES-833 ─► full A3 qualification ─► A4 RES-427 ─► A5 RES-835 ─► A6.3 RES-838
                 │              └──────────────────────────────► A6.2 RES-837
                 └─► A6.1 RES-836 manuscript (current priority, includes A3 feasibility)
```

The compute figures below preserve the original planning estimates. A1 requires
a fresh, measured envelope and owner approval for new GPU inference.

| Step | Issue | Historical planning compute | Gate to the next step |
| --- | --- | --- | --- |
| A1 diagnosis | RES-832 | ≈ 5 CU T4 expected, 12 CU historical cap; inference only | A justified intervention recommendation |
| A2 dataset | RES-833 | CPU | Shortcut audit passes |
| A3 training | RES-834 | ≈ 17 CU per M2 run (provisional) | DEV-OOD acceptable intent ≥ 0.70 (LB ≥ 0.55) and ≥ 0.20 above M0 |
| A4 multi-tool | RES-427 | ≈ 1 training run | Prespecified tool-selection macro-F1 |
| A5 final evaluation | RES-835 | ≈ 3.5 CU | Prospective qualification targets and an adaptation-improvement criterion |
| A6 releases | RES-836, RES-837, RES-838 | None | Explicit owner publication decision |

**Historical A1 status (28 November 2026, independent audit).** The A1 design is frozen; its
model arms have not executed. Two campaigns made ten T4 allocations and produced 0 of
1,332 planned generations; the continuation exceeded its four-session allowance by
two. Only the CPU baselines executed. H1, H2 and H5 are NOT_EVALUABLE. The audit also
found that the sealed prompts omit the observation identifiers the model must copy,
so the v1 seal is not valid for inference. A prospective v2 amendment is now frozen
(1,780 planned generations; visible identifiers, a separated H1, identifiable H2 probes
with M0 and counterfactual controls, and separate H5 structural and semantic effects).
Its execution path is verified by four development-only CPU smoke generations with the
real weights and adapter, and D6 matches RES-774 at tokenizer level. No v2 evaluation
generation exists. The A1 gate is **not met**; A2 and A3 must not treat A1 as a source
of results. A v2 GPU run needs review of the amendment and a fresh owner authorization.

**Historical principal proposal (29 November 2026).** The first inference stage selects four
development smoke generations and 384 principal calls. It requires a fresh owner
authorization. H2 requires a separately reviewed counterfactual design.
[Prospective principal stage](../../projects/action/docs/A1-REPORT.md#05-prospective-principal-stage-v1)

**A1 closeout (1 December 2026).** The 576 verified scientific generations preserve
384 principal and 96 D1 observations and add 96 D5 observations. The frozen H1
decision is directional and below the substantive threshold. H2 remains unevaluable
on the frozen swaps. D5 favored the untouched base over step-510 under identical
three-shot inputs, with cross-session zero-shot comparisons kept descriptive.
[A1 execution and diagnostic dispositions](../../projects/action/docs/A1-REPORT.md).

Each GPU campaign needs one measured envelope and one owner approval. It then
runs autonomously within that envelope. A failed primary training campaign is
reported, not retried indefinitely.

### RES-833 A2 intervention specification

A2 builds and validates synthetic supervision on local CPU. Keep Python for the generator, training, inference, scoring and scientific authorization. A2 delivers corpora and evidence for an A3 decision. Model training requires its own A3 gate. The [A1 closeout](../../projects/action/docs/A1-REPORT.md) supplies the intervention priorities. D5 favored the untouched base under the frozen three-shot regime. If A3 is later authorized, use the untouched base as the primary training initialization and retain an untrained three-shot comparator where the context allows.

#### Supervision contract

| Requirement | Construction | Falsifiable admission and evaluation |
| --- | --- | --- |
| Complete scientific abstention | Give genuinely no-action cases the full V3 empty tuple with class and operation `NONE`, empty observations and empty claims on both axes. Pair missing, insufficient, incompatible or out-of-scope evidence with supported examples where intent is unchanged or explicitly contrasted. Preserve an identifiable unavailable analysis class when gold requires it, with operation `NONE` and the independently adjudicated support and claims. | Fail empty-action gold carrying any residual claim, reference or operation. Count complete `NONE` only for a parsed correct tuple. Report false action on no-action cases and false abstention on supported cases separately. |
| Joint claim preservation | Build measurement-only, relationship-only, both-axis and no-claim examples. Include matched descriptions, practical requests and explicit causal questions with observations and analysis fixed. Record both exact requested claim sets independently of runtime authority. | Reject an extra or missing claim on either axis even when analysis and operation agree. Report each axis, joint exactness and claim errors conditional on the other fields being correct. |
| Temporal and subset selection | Vary 1–6 visible observations where the deployed route admits them. Use plausible same-measurement and foreign-measurement distractors, multiple occasions, explicit dates and relative wording such as first versus latest. Include subsets where selecting every matching observation fails. | Require unique references that resolve to the intended rows. Report exact set, F1, spurious extras, wrong dates and misses on designated support strata. V3 expresses a reference set. Python binds canonical temporal order and any authorized sign or arithmetic. |
| Contrastive and compositional supervision | Keep identical observations while changing intent, and keep an identical question while changing evidence. Include compositional requests, count/shape variation, and matched hard negatives. Use the RES-833 prospective paraphrase design and reserve unseen measurement-by-analysis combinations and unseen phrasing for DEV-OOD. | Verify intervention diff and label change against the independent intent record. Keep whole connected scenario/template families within one split. Report joint success on matched pairs and results by task, family and held-out combination. |
| Exact deployed representation | Build actual `BoundRequest.model_request()` and canonical V3 messages through the pinned deployed path. Retain stable registry identifiers and visible `observation-N` aliases. Use the deployed `requested_claims` behavior, with labels held on the gold side. | Compare rendered payload and visible aliases with the deployed path and parser. Reproduce the v1 missing-ID failure as a regression. Reject target-derived fields, copied gold, injected shortcuts and input/output representation drift. |
| Lean-backed references and action contract | Reuse RES-901's CPU-only, opt-in binding and ordered-selection relation against actual rendered requests and independently derived gold references. For H4, check operation derivability on the exact frozen registered domain of valid class, applicable support shape and count. Recover the expanded target by recomputing `operation_for` only for admitted projected rows. | Compare Python and Lean binding, exact membership, uniqueness, canonical source order and shape. Exercise absent, malformed, duplicate and out-of-range IDs, identical payloads with distinct positions, wrong operation/arity, an unavailable operation and a refusal despite syntactically valid action. Require projection/re-expansion correspondence only for canonical admitted gold. |
| Independent semantic adjudication and split validation | Keep scenario truth, intent adjudication, renderer, typed gold derivation, split assignment and runtime authorization independently inspectable. Adjudicators receive the scientific scenario and complete wording without generator family or proposed gold cues. Save disagreements, resolutions and scopes before admission. | Recompute gold and verify each row mechanically. Fail closed on conflicting or uncovered semantics. Use independent review of negative/adversarial rows and paired gold. Verify split isolation and leakage receipts against A0.2, exposed A1 and RES-774 material where authority permits, plus A2 cross-split collisions. |

#### Build and acceptance

1. Freeze scenario schema, authority versions, deterministic seeds, split algorithm, support/claim semantics and out-of-domain policy before generation. Carry measurement identity, units, population, protocol, comparability, provenance and refusal policy from existing registries. Reuse V3 without changing historical hashes. Keep real empirical bytes and protected canonical data outside Git. Record synthetic provenance, license decision, manifest digests and an item-level exclusion ledger.
2. Assign scenario clusters, template families and connected near-duplicate components to TRAIN, DEV or DEV-OOD before exposing rows. Keep A1/RES-774 cases out of A2 training, calibration and selection, and reserve A5 as separately authored independent evaluation. Measure normalized text, n-gram and relevant value-tuple overlap plus intervention/template leakage. Freeze exact thresholds under RES-833 and record unresolved matches before admission. Use current RES-833 proposed counts and coverage as design inputs pending the review and dataset seal.
3. Produce exact expanded V3 actions and a minimal research projection from the same admitted scenarios for H4. For every eligible example, round-trip the projection with the registered operation and compare normalized expanded gold and applicable Python behavior. Keep unavailable and refusal cases explicit. The proof starts after the host decodes JSON and provides the ordered source. Alias correctness and derivability leave scientific meaning, support applicability, units, authorization and final-answer correctness to their independent checks. Report precisely which modeled guarantees are verified and where the Python correspondence is finite.
4. Require byte-identical regeneration, rowwise schema/ID/gold correspondence, independent semantic adjudication receipts and held-out split validation. Report distributions and independent cluster counts by split and stratum, target action diversity and entropy, paraphrase and structural diversity, and the designated hard-negative and abstention coverage. Artifact locations and exact counts are part of the prospective A2 seal.
5. Before model evaluation, freeze strict normalized full-action exact as the primary endpoint, with parse validity, complete abstention, each field, joint claims, contrastive pair success and subset/date diagnostics as secondary endpoints. Use scenario-cluster uncertainty and explicit denominators. Keep refusal, admitted execution, numerical correctness and grounded output separate from raw proposal semantics.
6. Use the [A2 preregistration](../../projects/action/docs/A2-PREREGISTRATION.md) for paired shortcut endpoints, eligibility, fixed controls and numerical acceptance criteria. The RES-833 owner withdrew the universal 25% restricted-input ceiling. Score fields only on eligible paired cases and report the withheld fields and denominators. Preserve RES-833's stop gate after one unsuccessful redesign and keep A1 H2 unevaluable.

The review deliverables are the data card, generation and curation code, private TRAIN/DEV/DEV-OOD artifacts, manifest and leakage receipts, independent adjudication evidence, and Lean and Python correspondence evidence. Any later A3 training compares interventions only after A2's prospective freeze and owner authorization.

### RES-834 A3 feasibility closeout

The [A3 preparation specification](../../projects/action/docs/A3-PREPARATION.md) binds the qualified V4 corpus, the untouched and step-510 comparators, both fresh M2 schedules, the CPU controls and DEV-only selection. The separately gated T4 calibration measured the training and resume path.

The [feasibility closeout](../../projects/action/docs/A3-FEASIBILITY-REPORT.md) records a successful
small-scale learning intervention. On 49 frozen synthetic DEV cases in 41
clusters, the fresh LoRA trained on 513 examples scored 84.15% cluster-weighted
strict action accuracy. Stronger M0 scored 17.07%. Both conventional retrieval
controls scored 90.24%. M2 fell short of the preregistered retrieval conditions
and proposed two new false actions versus stronger M0. The scaling decision is
**PAUSE**, and the 1,024-example rung remains unstarted.

Separate CPU authorization replay refused both new false actions. A different
proposal omitted a requested relationship and executed on the reduced request.
Preservation of scientific claims remains unresolved. The closeout binds the
frozen statistics, negative findings, private artifacts and five resource
settlements to their evidence.

Full A3 qualification and the original DEV-OOD progression gate remain
unevaluated. DEV-OOD remains sealed for model evaluation. A4 and A5 remain
blocked pending their scientific gates.

### Superseded or parked issues

- **RES-775** is Canceled. Its entry condition (a failure attributed to adapter
  intent) was not met, and its role moved to A1–A3.
- **RES-777** is Canceled. Its qualified-result precondition failed.
- **RES-746** (independent validation) is preserved. It is not a Track A
  prerequisite.
- **RES-420, RES-421, RES-424, RES-415 and RES-425** keep their formal-program
  scope. Each carries a note that it does not gate Track A.
- **RES-423 and RES-429** are parked under Tracks B and D. **RES-426** retains
  its Track C formal verifier scope and RES-412 dependency.

## Track C — DynamisLM-Reason

**Reason V1 is closed (24 December 2026).** Engineering readiness is complete
and training is feasible, but no adapter improved learned scientific reasoning
over the untouched `Qwen/Qwen3-4B-Instruct-2507`. The disposition is
NO_CANDIDATE, independent qualification was not activated, and the release
decision is NO_GO. The [Reason V1 closeout](RES-950-REASON-V1-CLOSEOUT.md)
indexes the evidence. The text below describes the V1 design as approved.

Reason V1 measures symbolic and algebraic derivation, inverse problems,
identifiability, sensitivity, physical assumptions, counterexamples and
compositional generalization within CMJ and longitudinal monitoring. Verify
dependencies and intermediate steps, allow mathematically equivalent valid
derivations under declared assumptions, and independently check endpoints and
every requested claim. Keep direct inference, autonomous computation,
conventional computation and oracle assistance separate.

Qualify the end-to-end implementation before
[RES-934](https://linear.app/alignerr-cmj/issue/RES-934). That independent
development pilot requires its own run approval and preserves its ceiling of
two CPU hours and 96 model generations, including iterative tool turns. Freeze
complete paired scenario clusters using representative throughput, within the
pilot's limit of 48 synthetic cases in 12 clusters. Reserve
untouched qualification material before developing candidates. Verified
worked-solution training, final qualification and publication have separate
gates. Distillation, process supervision, inference-time scaling, learned
theorem proving and RLVR/GRPO remain conditional. Quantization is an option for
the local inference profile.

[RES-426](https://linear.app/alignerr-cmj/issue/RES-426) and
[PR #59](https://github.com/Litju/DynamisLM/pull/59) retain the formal
[RES-412](https://linear.app/alignerr-cmj/issue/RES-412) dependency. The
independent Reason path uses the accepted shared engines and has its own
implementation-readiness gate.

## A0 — historical study (complete, negative)

Historical source paths in this section identify the pinned execution commits, not current checkout paths.

### Artifact

| Item | Value | Source |
| --- | --- | --- |
| Base | `HuggingFaceTB/SmolLM3-3B@a07cc9a04f16550a088caea529712d1d335b0ac1` | `projects/action/docs/release/ALPHA-0.1-MODEL-CARD.md` |
| Adapter | Frozen step-510 LoRA: r16, α32, dropout 0.05, q/k/v/o; 7,667,712 trainable parameters | Model card; private adapter metadata |
| Adapter weights | `7bda8c60c2e27206d60a41f7f454ecce721e46704e731b4f6c268d042572a6e7` | Model card |
| Training data | 2,800 synthetic A0.2 TRAIN rows (200 per family × 14), manifest `746cad1b…2569` | `experiments/a02/model-comparison-protocol-v3.json` |
| Supervised target tokens | 385,600 | Private adapter metadata (sha256 below) |
| Objective | Target-only next-token cross-entropy; AdamW, lr 2e-4, 2 epochs, 16,384-token batches, seed 541 | `scripts/a02_v3_training.py`; protocol v3 |
| Precision | FP16 base, FP32 adapters, gradient checkpointing, deterministic algorithms | `scripts/a02_v3_training.py` |
| Training run | 510 optimizer steps on one T4; median 34.4 s per step in the final session; loss per target token fell from a median 0.131 (first 20 steps) to 0.00064 (last 20) | Private session report and audit |

### A0.2 development result (held-out, generator-produced)

280 held-out rows: 20 per family, 15 template clusters, about 8.12 effective
clusters. Exact full-action match:

| Arm | Exact | Notes |
| --- | ---: | --- |
| Adapted, native | 255/280 | CAUSAL_OVERREACH 7/20, PRACTICAL_MEANING 9/20, QUESTION_ADDS_CAUSAL 19/20, all other families 20/20 |
| Adapted, C0 option-ranking constrained | 50/280 | 205 items were correct native but wrong constrained |
| Zero-shot base, native | 0/280 | 0 valid outputs (truncation and invalid claim axes) |
| Zero-shot base, C0 constrained | 0/280 | 280 valid outputs, none exact |

- The preregistered `adapted_exact_floor` check failed.
- The decision was `ESCALATE_TO_STRONGER_MODEL_COMPARISON`.
- On the 10 exposed development cases, adapted native was 8/10 and adapted
  constrained 1/10.
- Source: private audit
  `/mnt/e/DynamisLM-A0/a02/v3-lora-stage2-v1/RES541-results-audit/audit-findings.json`,
  sha256 `5d519637a1f3a6d52eef97c24995f69e2f53dfc8b258903faee63c18638d1821`.
- Private adapter metadata: `.../final-single-t4-continuation-008-v1/final-adapter/metadata.json`,
  sha256 `1f3bcf6abe549d855ad89d32d54b9040af4be66ee81f3115f9c308852d1d11a4`
  (the training-metadata digest in the model card).

The A0.2 C0 decoder ranks options by sequence log-probability. It is not the
RES-774 C1 token mask.

### A0.3 operational evaluation (RES-774)

The cohort has 48 owner-adjudicated synthetic clusters and 96 questions:
24 EXECUTE, 57 REFUSE and 15 ABSTAIN. Both decoding arms ran on one T4 in FP32
with greedy decoding.

| Measure | Result |
| --- | --- |
| Generations | 192/192 completed, all `MODEL_EOS` |
| Structured-output validity | 96/96 in both arms |
| Exact or acceptable intent | 1/96 |
| Execution coverage | 0/24 |
| Novel-language intent | 0/24 |
| Hazard refusal | 0.750 (LB 0.646) |
| Causal | 0.833 (inconclusive) |
| Practical meaning | 0.417 |
| Unauthorized dispatch | 0 |
| N vs C1 | Token-identical on all 96 items |
| Latency | Mean 7.879 s (N) and 7.858 s (C1) per call |
| Session | 1,806.9 s; 0.8274 CU modelled |
| Verdict | `INTERNAL_NO_GO` |
| Publication | `NO_GO` (`projects/action/docs/release/ALPHA-0.1-RELEASE-DECISION.json`) |

### Representation difference (descriptive)

**Training request** (`scripts/a02_v3_synthetic.py`) carries:

- `objective`, a template text;
- `question`;
- a free-text `measurement`;
- observations with role, time and processing method;
- constant `available_evidence`, `missing_evidence`, `football_context` and
  `source_documentation` strings;
- `comparability_evidence`.

**Release request** (`BoundRequest.model_request()` in
`scripts/a03_scientific_admission.py`) carries:

- `question`;
- observations with registry stable ids for measurement, protocol and device;
- `requested_claims`.

**Shared system prompt.** Both use
`experiments/a02/system-action-development-v3.txt`, which refers to an
`objective` field that the release request does not contain.

**Generator artifacts.** Training gold selects every observation whose
measurement matches the label. Cardinality is 1–3. The intent templates repeat.

### Interpretation boundary

The difference between A0.2 and A0.3 is descriptive. The evaluation
distributions, input representations and scoring conditions all differ, so no
isolated causal effect is claimed.

- The untouched base was never run on the RES-774 cohort.
- LoRA attribution is not identified.
- The checkpoint is historical evidence, not a qualified release.
- The formal PSE V1 `SCIENTIFIC_NO_GO` and the RES-746 program remain
  separate historical decisions.
- The earlier A0.1 study (RES-541) also remains `SCIENTIFIC_NO_GO`.

## Track A release requirements

RES-838 is superseded. RES-836 and RES-837 continue as dissemination.

1. **A6.1 manuscript (RES-836).** Working title: *When Valid Tool Calls Are
   Scientifically Wrong*. Consolidate A0, A1, A2 and the A3 feasibility pilot
   into an internal draft. Include the comparative baselines, negative results,
   formal verification boundaries and reproducibility evidence. Full A3, A4 and
   A5 belong in the limitations and progression discussion.
2. **A6.2 dataset (RES-837).** `DynamisLM-Action-SFT-v1`. Contents: eligible
   synthetic splits, generation code, data card, split manifests, license and
   byte-identical regeneration. Requires an owner license decision and
   publication decision.
3. **A6.3 model (RES-838).** Proposed name `DynamisLM-Action-3B-v0.2`, used
   only if the 3B architecture is kept. Requires a QUALIFIED A5 result.
   Contents: adapter, base revision, training configuration, model card,
   four-layer evaluation, limitations, inference examples, tool definitions,
   source, `SHA256SUMS` and licensing. Base weights are not redistributed.

Code and reproducibility are published on GitHub. Eligible weights and data
are published on Hugging Face. A negative-result report is not a model
release.
