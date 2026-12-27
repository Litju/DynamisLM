# RES-1030: the first Science adapter was stopped by its screen

**Decision: `VETOED`.** One adapter was trained on corpus release 3.2. The checkpoint screen stopped it before the benchmark questions, because it lost 3 of 24 general-ability probes and the limit was 2. The effect of the adaptation on the benchmark was not measured. No adapter is kept as a candidate, and the untouched foundation stays in use.

## What ran

| Item | Value |
| --- | --- |
| Charter | `fc9b195fb1491c400a26e81bb1d81b04388ef7c7680253148635b336d2a99714`, development study |
| Code | `ab2b3b2` |
| Foundation | `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554` |
| Training bytes | [Release 3.2](RES-1029-FACT-CORPUS.md), 221 rows, 17,495 supervised tokens, `8eba9aa994210cab609b8c67b8c878891185cd384399c5084010dc46a67d2814` |
| Recipe | QLoRA, rank 16, 3 epochs, learning rate 1e-4 |
| Updates | 84 planned and applied, none skipped, no overflow retry, foundation unchanged |
| Loss | 0.189 over the last epoch, on the training rows. The sealed metric calls it `validation_loss`, which is a wrong name: no held-out loss was measured |
| Adapter | `7349a27826eb3f446d940ad8afbd61ed471297e93780364362e4229bc6294cb5` |
| Compute | One T4, 3,048 s, 1.118 CU charged. The balance fell by 0.95 CU |

The base answers, the training and the screen completed on the first attempt. The last stage, the adapted model's benchmark answers, was never due. The decision replays from the retained bytes. The GPU was released and the account read back idle.

## What the screen found

| Check | Foundation | Adapted | Rule | Result |
| --- | ---: | ---: | --- | --- |
| General probes held | 24 of 24 | 21 of 24 | at most 2 lost | **3 lost: veto** |
| Registered problems correct | 6 of 12 | 4 of 12 | net loss at most 5 | 2 |
| Severe errors | 5 of 12 | 4 of 12 | net rise at most 5 | 1 new, 2 gone |
| Problem pairs with both right | 0 of 6 | 1 of 6 | no limit | 1 more |
| Median reply length | 375 tokens | 112 tokens | at least 0.05 of the foundation | 0.299 |

**The three lost probes** are arithmetic, spelling a word backwards and a weekday count. The foundation worked through each one step by step. The adapted model answered briefly and got them wrong, and it gained no probe:

- area of a rectangle with perimeter 46 cm and length 15 cm: -75 cm² (right: 120 cm²)
- "performance" backwards: "erofmop"
- 100 days after Wednesday: Tuesday (right: Friday)

**The screen problems moved both ways.**

- All three standard-deviation problems went from right to wrong. Two had the right set-up and a wrong final value, and one used a wrong formula.
- One of three problems with two unlinked methods went from severe to correct. The other two replies named the missing calibration but still stated the difference, so the grader did not accept them.
- Measurement error from two single jumps stayed wrong in both models. In one of the three, the error became severe.
- Three replies about a change in jump height stayed correct. They also stopped claiming an improvement in performance, which the foundation's replies did.

## What this means

- The adapter learned the style of its targets. Its replies were short and named limits.
- Calculation suffered. The targets, the recipe or both can be the cause, and this study cannot separate them. The problem targets have a median of 89 tokens, and earlier Reason adapters showed the same shortening. But some wrong replies do show their working and fail in the arithmetic. The recipe made three passes at a learning rate of 1e-4, and the training loss per token fell from 1.41 in the first pass to 0.19 in the last.
- The evidence is small but not empty. Each probe was sampled once, so chance can account for part of the losses. The foundation also held 24 of 24 in [B1](RES-1028-SCIENCE-B1.md). The rule is a precaution and not a measured effect size.
- **Nothing follows about whether domain adaptation helps.** The benchmark comparison did not run. The base model's benchmark replies are retained and were not graded.

## Changes and limits to know

- **The length rule was changed before any reply existed.** The owner lowered it from 0.3 to 0.05. It did not alter the outcome: the ratio was 0.299, so the old rule would have stopped the study as well.
- **The corpus audit was one statement.** The owner stated having read all 48 sampled rows and judged them accurate. The per-row grades in the retained audit file were filled in from that statement, and the owner did not enter them row by row.
- **The judges were calibrated and not used.** Two AI judges passed the 120 controls. Both are Claude models, and the controls are easier than real replies.
- **The screen reads some careful answers as errors.** A reply that says the true change is unknown, but also states the forbidden difference, counts as wrong or severe. This did not cause the veto.

## Compute of the B2 and B3 campaign

| Run | CU | Minutes | Allocation |
| --- | ---: | ---: | --- |
| Corpus pilot, stopped | 0.399 | 18.1 | 1 |
| Corpus run, release 1 | 1.740 | 79.1 | 2 |
| B3 | 1.118 | 50.8 | 3 |
| **Total** | **3.26 of 8** | **148 of 300** | **3 of 3** |

Every authorized allocation is used. The training grant expires on 10 January 2027. Neither unused units nor the grant authorizes another run.

## For the B4 decision

The training code worked. If Science adaptation is tried again, the first question is what costs general ability: short targets, the strength of the recipe or both. A held-out loss and general probes during training would show when it starts. That needs a new corpus, a new charter and a new decision by the owner.
