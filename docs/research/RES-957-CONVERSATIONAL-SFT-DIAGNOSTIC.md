# RES-957 conversational SFT diagnostic

**Disposition: NO_CANDIDATE. The first 32-row adapter is worse than its foundation. The corrective adapter fails its registered TRAIN criterion and shows no gain over the foundation in the replies graded so far. The 512-row curriculum was not built or trained.** This is public synthetic development evidence and makes no qualification claim.

## Setup

Foundation: `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554`, Apache-2.0, native chat template, NF4 with FP16 compute on one T4. Every arm used temperature 0.7, top-p 0.8, top-k 20, seed 957 and at most 2,048 new tokens unless stated.

Training: TRL SFTTrainer and PEFT, rank 16, alpha 32, all linear layers, learning rate 1e-4, batch 2, 5 epochs, 80 updates, none skipped, 4,939 supervised tokens per epoch, 99 seconds. The tensors were checked for assistant-only supervision with the end token. The foundation was unchanged and the reloaded adapter matched by digest. TRL's loss matched an independent calculation on a tiny model. Mean epoch loss fell from 1.771 to 0.322.

## Results

Joint means a finished reply, all required values found by a deterministic screen, and approval by a reviewer who could not see the arm. Reviewers were AI agents. Each cell is one sampled reply per case.

| Arm | Probes /8 | TRAIN subset /8 | DEV /8 | DEV pairs /4 | Severe errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Foundation | 8 | 7 | 5 | 2 | 1 of 24 |
| 32-row adapter | 2 | 3 | 3 | 0 | 6 of 24 |
| 32-row adapter, greedy | - | 2 | 1 | 0 | 3 of 16 |
| Foundation told to use at most 130 words | - | 3 | 4 | 0 | 7 of 16 |

On 32 harder cases from 16 families that never enter training, the foundation scored 18 joint, 6 of 16 pairs and 4 severe errors. Seven replies hit the token limit. The first adapter was run on this set only later, beside the corrective one. This set was committed after the adapter's first answers had been generated and read. Its families were drafted before that, but three small fixes to them came after, so it was not frozen blind to those answers.

Three replies were approved by the reviewer but failed the number screen: two from the foundation (one DEV, one harder set) and one from the brief foundation. The table uses the strict score. The adapter gains nothing from the lenient one.

## Reading

The adapter fails the continuation criteria. Example errors are an end velocity of 144.35 m/s from omitting mass, a lower bound above its upper bound, and a program named as the cause of an uncontrolled change.

The most likely cause is the target format. Without training, a brevity instruction alone lowers the foundation from 12 to 7 of 16 on the same questions, close to the adapter's 6. The targets were similarly short. Overfitting to 32 rows is not excluded.

Over the 24 shared cases the foundation wins 13 discordant cases and the adapter 1 (exact sign test, p = 0.002; paired cases are not fully independent). The harm is clear. The brevity effect is weaker evidence: 7 against 2 discordant cases, p = 0.18. One reviewer accidentally saw part of another packet, without arm labels.

The foundation already meets the absolute TRAIN and DEV thresholds, so only a comparison against it can show learning.

## Corrective test

One corrective run was registered in RES-957 before execution. Questions, order, model, optimizer, 5 epochs, 80 updates and seed match the first run. Only the targets changed, to full-length, scientifically curated solutions: 17 foundation-written answers accepted by an independent AI review and 15 replacements drafted by that reviewer. The 15 were read and recomputed separately without finding an error. Every row was bound by digest to its frozen question and passed the mechanical screen. There is no human scientific sign-off, and this is not a pure length ablation.

A later audit found that the first mechanical screen recomputed no arithmetic in 42 of the 63 candidates because it could not read LaTeX. The repaired screen recomputes arithmetic in 55 passing candidates, rejects one for a false equation and finds nothing it can recompute in 7. All 32 questions still have a passing candidate. The first attempt at an independent review was stopped by a provider safeguard; the review was then done outside this session and attached to RES-957. An early second-seed run of the foundation was cancelled without output and repeated in this run.

Training covered 12,880 supervised tokens per epoch in 184 seconds. One of 80 updates was skipped by FP16 loss scaling. Mean epoch loss fell from 1.228 to 0.500. The foundation was unchanged and the reloaded adapter matched by digest.

### Grading is incomplete

All 240 replies were placed in eight blinded packets with the first run's brief. A provider safeguard stopped the reviewers of packets 0, 2 and 6, so 82 replies have no verdict and were not graded by other means. The table gives passes among graded replies. The range is what the full cohort could still reach, because an ungraded reply can pass only if it finished and shows the required values.

| Cohort | Foundation graded | Foundation range | Corrective graded | Corrective range | First adapter graded |
| --- | ---: | ---: | ---: | ---: | ---: |
| Probes, of 8 | 5/5 | 5-8 | 5/5 | 5-8 | - |
| TRAIN subset, of 8 | 4/5 | 4-7 | 2/5 | **2-5** | - |
| DEV, of 8 | 1/3 | 1-5 | 2/3 | 2-6 | - |
| Harder set, two seeds, of 64 | 27/44 | 27-42 | 22/44 | 22-38 | 4/44 |

On the graded harder replies the foundation and the corrective adapter each have 4 severe errors, and the first adapter has 21. The foundation finished 53 of 64 harder replies and the corrective adapter 63. All 35 foundation replies graded in both runs received the same joint result each time.

### Reading

The registered pass needs at least 6 of 8 TRAIN cases. The corrective adapter can reach at most 5, so it fails whatever the missing verdicts say. The other criteria are undecided. One of its three TRAIN failures is borderline: the reply rejects the formula and gives the right rise but does not say that mass must be squared. If that grade were reversed the TRAIN criterion would be undecided too. The adapter would then also need a net gain of at least 9 among the 20 ungraded harder replies per arm.

Longer curated targets removed most of the damage: against the first adapter the corrective one wins 19 discordant harder cases and loses 1. They did not produce a gain over the foundation, which wins 12 and loses 7 (sign test p = 0.36). That is not evidence of a difference in either direction. Repeated seeds of one case and paired cases are not independent.

Remaining errors in the corrective adapter include omitted body weight, halved flight time after an uneven landing, a missed order confound and declining a valid comparison.

## Resources and artifacts

Three T4 allocations moved the balance from 452.42 to 450.93, or 1.49 existing CU of the 2 CU diagnostic limit. The corrective run used 0.73. No GPU remains assigned. Artifacts are private, under `~/.local/share/dynamislm-evidence/RES-957/`.

| Artifact | SHA-256 |
| --- | --- |
| `adapter-diag/adapter_model.safetensors` | `3fb19881c7e8edc79a6da1da5c8c7ffd7b6a38e1bc189d7711ba039adf7036b2` |
| `round1-outputs.jsonl` | `314c85856b09f12f813ccf8f6d5a68f5d31ba0cf22e239f12e7fcf42df8b5b70` |
| `corrective/adapter-corrective/adapter_model.safetensors` | `fe6be8edd42fc1d69a6b9095d53edb9c349e0df7b367b18a5b801d43ddaee12c` |
| `corrective/train.jsonl` | `fa8bc62bfc23f99d45eb3f93e7db65f420143bea57092c37e33afaec25244d6a` |
| `corrective/round2-outputs.jsonl` | `bde47d409f329eadfd07faac84391fbc62cdb6fed5f797a2518fdc2e78512ee0` |
| `corrective/partial-rows.json` | `30704cab57233b7457ef8824e6cde105b6c23a401e0c1d0aa2392268272fc010` |
| `review1/scores.json` | `438334632ddb06997bbba785ef1d54de5910c740196c5033bec687546e40dfb1` |

Both adapters are kept as evidence and neither should be used in place of the foundation. To load it on a CUDA host with `projects/reason/conversation` on the path:

```python
import worker
tokenizer, model = worker.load("adapter-diag")
rows = worker.read_rows("prompts.jsonl")  # {"id", "messages": [{"role": "user", ...}]}
worker.generate(tokenizer, model, rows, "replies.jsonl", "adapter")
```

`python -m projects.reason.conversation.corpus diagnostic <new-dir>` and `... structural-dev <new-dir>` rebuild the exact cohorts. `python -m projects.reason.conversation.score` replays the scores from the retained verdicts.
