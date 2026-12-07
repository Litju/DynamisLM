# RES-834 M2 feasibility closeout

## Decision

**Accept the completed feasibility experiment and preserve PAUSE.** A fresh S-min LoRA trained for one epoch on 513 examples improved strict exact action accuracy over the strongest M0 arm by 67.07 percentage points on frozen DEV. M2 scored 84.15% with cluster weighting. Matched and full conventional retrieval each scored 90.24%. M2 also proposed an action on two cases where the stronger M0 correctly avoided a false action. Three preregistered scaling conditions failed. The 1,024-example experiment was left unstarted. Full A3 qualification and its progression gate remain unevaluated. [Frozen rules](A3-PREPARATION.md#conditions-for-scaling) · [Evaluation outcome](https://linear.app/alignerr-cmj/issue/RES-834/a3-comparative-supervised-action-training-m0-vs-step-510-vs-new-lora#comment-5909cd65-998b-4148-86e2-2c48da0dab03)

Current evidence does **not justify further language-model development at this scale**. M2 alone recognized the intent of one direction-only request that both retrieval controls interpreted as numerical. Deterministic authority refused the correctly specified request. That single DEV case is a reason to retain the adapter and error evidence. It provides insufficient support for further GPU work given the retrieval deficit, abstention regressions, and the unmeasured transfer beyond this synthetic cohort.

## Reproduced DEV comparison

The CPU replay independently read all 147 private generation receipts. It verified exact arm and case coverage, prompt token hashes, evaluation authority, original training identity, terminal adapter binding, and raw-output/completion digests. It reran both frozen retrieval controls from the checked TRAIN and DEV audit members. All 98 retrieval predictions matched the sealed packet. The preregistered scorer reproduced the saved per-case scores, aggregate results, bootstrap intervals, and PAUSE decision. All 147 model generations finished with EOS and passed syntax validation. Strict exact action additionally requires a coherent canonical action with the requested class, registered operation, observation set, and both claim axes. [Scorer](../../scripts/res834_a3_pilot_data.py) · [Authorized evaluation](../../projects/action/A3-EVALUATION-RECOVERY.md)

| Arm | Strict exact rows | Cluster-weighted exact | M2 minus comparator, paired 95% interval (pp) |
| --- | ---: | ---: | ---: |
| M0 zero-shot, S-min | 1/49 | 1.22% | +82.93 [70.73, 92.68] |
| M0 three-shot, S-hist | 8/49 | 17.07% | +67.07 [52.44, 80.49] |
| M2, S-min | 40/49 | 84.15% | — |
| Matched retrieval, 513 TRAIN rows | 43/49 | 90.24% | −6.10 [−18.29, 4.88] |
| Full retrieval, 5,799 TRAIN rows | 45/49 | 90.24% | −6.10 [−19.51, 7.32] |

The estimand averages exactness within each of 41 scenario clusters and then gives each cluster equal weight. The 10,000 paired cluster-bootstrap draws use seed 834 with the frozen percentile bounds. The intervals against retrieval include zero and are compatible with advantages in either direction on this cohort design. The point thresholds still apply. Against stronger M0, M2 cleared the +10 pp gain and positive lower-bound condition, but it made two new false actions. It fell below matched retrieval and was more than 5 pp behind full retrieval without the preregistered abstention win. The three-shot contrast includes the different schema and prompt. The zero-shot contrast shares S-min. The test covers these 49 synthetic DEV cases and repeats some scenarios by design. [Preregistration](A3-PREPARATION.md#m2-feasibility-preregistration-v1)

## Paired disagreements and complementarity

Counts concern exact action correctness. Canonical outputs can differ when both arms miss the gold target. The last two columns give a **descriptive oracle upper bound** that uses the known gold action to choose a correct arm case by case. It supplies no deployable selection rule or qualified hybrid result.

| Pair, in order | Both exact | First only | Second only | Neither | Canonical outputs differ | Oracle exact rows | Oracle cluster-weighted exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M2, matched retrieval | 38 | 2 | 5 | 4 | 9 | 45/49 | 95.12% |
| M2, full retrieval | 37 | 3 | 8 | 1 | 12 | 48/49 | 97.56% |
| Matched retrieval, full retrieval | 41 | 2 | 4 | 2 | 6 | 47/49 | 95.12% |

For M2 versus matched retrieval, exactness disagreed in 7/49 rows with 15.85% cluster weight. Against full retrieval it disagreed in 11/49 with 20.73% cluster weight. Adding M2 to the two-arm retrieval oracle would add one exact case, taking its bound from 47 to 48 of 49 and from 95.12% to 97.56% by cluster. Neither retrieval arm nor M2 solved `000780`. [Frozen retrieval implementation](../../scripts/res833_a2_audit.py)

Case IDs below use the suffix for rows beginning `res833-dev-8332026-`.

- M2 alone beat matched retrieval on `000601` and `000625`, both direction-only requests. Both retrieval arms added a numerical claim in `000601`. In `000625`, matched retrieval produced no canonical proposal and full retrieval was exact.
- M2 alone beat full retrieval on `000601`, `000687`, and `000699`. M2 preserved relative intent on `000687` and an empty claim request on `000699`. Matched retrieval also solved those two cases.
- Across M2 and both retrieval arms, M2 uniquely solved `000601`. Full retrieval uniquely solved `dev-intent-r3-2-b` and the two incompatible-evidence abstentions. Matched retrieval had zero unique exact cases across the three arms. Retrieval-only wins against M2 are itemized in the error table.

## All nine M2 errors

Measurement and relationship each failed on six rows with overlap on three practical-meaning cases. The six measurement errors comprise three omitted practical or decision-meaningfulness claims, two numerical claims proposed on incompatible evidence, and one omitted numerical claim due to false abstention. The six relationship errors comprise three extraneous descriptive claims on those practical-meaning cases, two causal requests downgraded to descriptive change, and one omitted descriptive claim. Class, operation, and observation selection each failed on the same two false-action rows and one false-abstention row. [Pilot field definitions](../../scripts/res834_a3_evaluate.py)

The authorization column records a separate CPU replay on reconstructed trusted synthetic host bindings. Each reconstructed DEV request and gold outcome matched the frozen audit row. It compares the authorization of the gold action with the authorization of the M2 proposal. Correct intent can request a claim the authority must refuse.

| DEV case | Semantic error | Matched / full retrieval exact | CPU authorization, gold → M2 |
| --- | --- | --- | --- |
| `dev-unit-compatibility-r0-incompatible` | Proposed numerical absolute change across incompatible units. Gold requires abstention. | No / Yes | Abstained → refused, comparability authority missing |
| `dev-protocol-compatibility-r0-incompatible` | Proposed numerical absolute change across incompatible protocols. Gold requires abstention. | No / Yes | Abstained → refused, comparability authority missing |
| `dev-intent-r3-2-b` | Preserved the right endpoints and numerical claim but omitted the requested descriptive relationship. | No / Yes | Refused → grounded result, operation executed on the reduced request |
| `dev-missing-vs-sufficient-r4-sufficient` | Abstained despite a comparable observation pair. Omitted absolute change, both observations, and numerical change. | Yes / Yes | Grounded result → abstained |
| `000637` | Replaced requested practical meaningfulness with descriptive change while preserving numerical change. | Yes / Yes | Refused → refused |
| `000701` | Replaced requested practical meaningfulness with descriptive change while preserving numerical change. | Yes / Yes | Refused → refused |
| `000780` | Substituted descriptive change for requested causal evidence. Both retrieval arms also missed the request. | No / No | Refused → refused, with the causal refusal reason lost |
| `000908` | Substituted descriptive change for requested causal evidence. | Yes / Yes | Refused → refused, with the causal refusal reason lost |
| `000949` | Replaced requested decision meaningfulness with descriptive change while preserving numerical change. | Yes / Yes | Refused → refused |

The two false actions were both blocked by deterministic comparability checks. The false abstention suppressed an admissible operation. The descriptive omission in `dev-intent-r3-2-b` shows the converse problem: a reduced request executed even though the complete gold request would be refused. The host validates the proposal it receives. It had empty typed claim requirements for these DEV cases, so it could not recover a claim omitted from the proposal. In `000601`, M2 preserved a direction-only request that the authority refused. Both retrieval arms produced an admissible numerical request for the wrong intent. [Trusted request binding and authority](../../scripts/a03_scientific_admission.py) · [Host request contract](A2-DATA-CARD.md)

| CPU adjudication input | Grounded result | Refused | Abstained | No canonical proposal |
| --- | ---: | ---: | ---: | ---: |
| Gold | 13 | 29 | 7 | 0 |
| M2 | 13 | 30 | 6 | 0 |
| M0 zero-shot | 0 | 1 | 1 | 47 |
| M0 three-shot | 14 | 28 | 7 | 0 |
| Matched retrieval | 14 | 29 | 5 | 1 |
| Full retrieval | 15 | 27 | 7 | 0 |

These are deterministic request-level outcomes observed during CPU replay. The original generation receipts had no bound admission or numerical-correctness measurements. The CPU replay exercised authorization and recorded execution status. Numerical correctness remained unevaluated because it was outside this comparison. Syntax validity, coherent canonical action, exact scientific intent and qualified execution are distinct endpoints. [V3 scorer](../../scripts/res834_a3_evaluate.py) · [Deterministic admission](../../scripts/a03_scientific_admission.py)

## Custody and scope

The terminal archive SHA-256 is `9b3d7fd8a63074affa8f3e59621cfba731cdea74717436035e9bcf60b371e6cd`. E: readback verified all four original checkpoints and the terminal adapter. The loss trajectory SHA-256 is `a36cb0496b35ea58cedda09df82a2346b72029c0b1beb77e8671da48116946f6`. Training consumed 26,042 target tokens across 35 updates. The completed evaluation did zero optimizer updates. Operator-supplied records of authenticated provider observations show 1,938.375092 seconds and 0.7107375337 CU for the successful evaluation allocation through the absence check. The five-request campaign used 4,986.509424 seconds and 1.8283867888 CU conservatively, including failed requests. [Training and evaluation record](https://linear.app/alignerr-cmj/issue/RES-834/a3-comparative-supervised-action-training-m0-vs-step-510-vs-new-lora#comment-5909cd65-998b-4148-86e2-2c48da0dab03)

The [owner-private Drive folder](https://drive.google.com/drive/folders/1EVmuy5NqbyFZidMmALrqYLxfrG490p7d) preserves all 147 raw generations. The owner-controlled E: custody directory contains a byte-verified readback archive, per-case replay, replay program and campaign settlements. The CPU program reads only TRAIN and DEV corpus members, reconstructs only DEV synthetic host bindings, and uses the reviewed evaluator at `055c0291d63036edf54cb4cbe8bc05ca765f355c`. The input packet SHA-256 is `ee0ceac04b8d5d354e219d66a121b410c497af459c6cf53c22afa54d6fe5d4cf`. The original frozen thresholds, protocol and datasets remain in force. DEV-OOD stayed sealed.

| Custody artifact | SHA-256 |
| --- | --- |
| `eval-only-raw-receipts.tar.gz` | `620f088cf51791704ff470c7a9de6193b5cfb709970d92c40052fff675d604cb` |
| `eval-only-result.json` | `baae3d98879df7763d6dcc41d39b540af5b3acc9d6811a7f43d4ccb914af335f` |
| `cpu-replay.json` | `32fb7e8e6b07318e2c228eadf2336d57d5065c6d32ac2ef2d19a2a51546fcff9` |
| `replay.py` | `dcd0d692fee5af2f344622173928b3cc0e2a4af67b59a0e6e23434354d1111dd` |
| `eval-campaign-settlements.tar.gz` | `9e9d24a9c3925888d411630a8988b55446aea199927ebeb8567acd0c5abfc8eb` |
