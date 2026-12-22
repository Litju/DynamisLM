# RES-957 conversational SFT diagnostic

**Disposition: NO_CANDIDATE. The 32-row adapter is worse than its foundation. The 512-row curriculum was not built or trained.** This is public synthetic development evidence and makes no qualification claim.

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

On 32 harder cases from 16 families that never enter training, the foundation scored 18 joint, 6 of 16 pairs and 4 severe errors. Seven replies hit the token limit. The adapter was not run on this set. This set was committed after the adapter's first answers had been generated and read. Its families were drafted before that, but three small fixes to them came after, so it was not frozen blind to those answers.

Three replies were approved by the reviewer but failed the number screen: two from the foundation (one DEV, one harder set) and one from the brief foundation. The table uses the strict score. The adapter gains nothing from the lenient one.

## Reading

The adapter fails the continuation criteria. Example errors are an end velocity of 144.35 m/s from omitting mass, a lower bound above its upper bound, and a program named as the cause of an uncontrolled change.

The most likely cause is the target format. Without training, a brevity instruction alone lowers the foundation from 12 to 7 of 16 on the same questions, close to the adapter's 6. The targets were similarly short. Overfitting to 32 rows is not excluded.

Over the 24 shared cases the foundation wins 13 discordant cases and the adapter 1 (exact sign test, p = 0.002; paired cases are not fully independent). The harm is clear. The brevity effect is weaker evidence: 7 against 2 discordant cases, p = 0.18. One reviewer accidentally saw part of another packet, without arm labels.

The foundation already meets the absolute TRAIN and DEV thresholds, so only a comparison against it can show learning.

## Corrective test, not completed

A single corrective run was registered in RES-957 before execution. It changes only the targets, to full-length solutions written by the foundation from the verified ones. A later audit found that the first mechanical screen recomputed no arithmetic in 42 of the 63 candidates because it could not read LaTeX. The repaired screen recomputes arithmetic in 55 passing candidates, rejects one for a false equation and finds nothing it can recompute in 7. All 32 questions still have a passing candidate. The required independent review of those targets did not run because the AI reviewers were stopped by a provider safeguard. No unreviewed target was trained on. The foundation's second-seed run was cancelled with no output kept.

## Resources and artifacts

Two T4 allocations moved the balance from 452.42 to 451.66, or 0.76 existing CU, after late settlement. No GPU remains assigned. Artifacts are private, under `~/.local/share/dynamislm-evidence/RES-957/`.

| Artifact | SHA-256 |
| --- | --- |
| `adapter-diag/adapter_model.safetensors` | `3fb19881c7e8edc79a6da1da5c8c7ffd7b6a38e1bc189d7711ba039adf7036b2` |
| `round1-outputs.jsonl` | `314c85856b09f12f813ccf8f6d5a68f5d31ba0cf22e239f12e7fcf42df8b5b70` |
| `review1/scores.json` | `438334632ddb06997bbba785ef1d54de5910c740196c5033bec687546e40dfb1` |

The adapter is kept as negative evidence and should not be used. To load it on a CUDA host with `projects/reason/conversation` on the path:

```python
import worker
tokenizer, model = worker.load("adapter-diag")
rows = worker.read_rows("prompts.jsonl")  # {"id", "messages": [{"role": "user", ...}]}
worker.generate(tokenizer, model, rows, "replies.jsonl", "adapter")
```

`python -m projects.reason.conversation.corpus diagnostic <new-dir>` and `... structural-dev <new-dir>` rebuild the exact cohorts. `python -m projects.reason.conversation.score` replays the scores from the retained verdicts.
