# RES-833 A2 scientific intervention

A2 targets the errors observed in A1 through synthetic supervision for complete abstention, joint claim preservation, and temporal evidence selection. The principal inputs use the operational V3 representation with visible aliases and empty host claim fields for ordinary untyped questions. A1's closeout prioritized this representation and left the enriched claim, measurement and comparability interventions outside that recommendation. [A1 closeout](A1-REPORT.md)

The supervision target preserves the requested action and claim levels. The trusted execution path independently applies capability, comparability, provenance, measurement and claim authority. A proposed analysis may be scientifically identifiable even when the runtime cannot perform it. For a complete abstention, both claim axes and the observation list are empty, with class and operation `NONE`.

## Formal correspondence

The Lean operation inventory covers 11 analysis classes plus `NONE` over 17 selected counts, for 204 combinations. Scalar absolute change with two references is the only combination that derives a model-visible operation. The conformance driver tests all 204 values against `operation_for`, tests 188 canonical expanded action projections, and exercises 12 positive and adversarial cases. The original 80-case binding suite reproduces the missing-ID failure on historical v1 rendering and complete alias insertion on the v2 repair.

S-min has three fields. Expansion recovers the operation on well-formed inputs with unique, visible references and a coherent class, operation and abstention shape. Lean connects the number of valid references to the length of the selected ordered source. Both directions preserve the reference and claim fields. The proof starts after host decoding. The CPU executable comparison covers the registered operation inventory and the tested Python adapter paths. Scientific applicability and authorization remain separate. The six checked theorems use only standard Lean axioms or are axiom-free.

## Pilot gate

The [preregistration](A2-PREREGISTRATION.md) defines the admission criteria before a full build can run. The paired shortcut controls compare fixed predictions on eligible endpoints and use the same held-out rows and case weights across arms. Eligible evidence adequacy comparisons keep intent fixed. The metadata control uses the deployed host fields. The first exploratory design had 233 repeated cross-split ordered observation tuples and omitted its pairs from the candidate export. It did not qualify.

Two independent blinded Luna reviewers assessed 21 exploratory questions with their visible observations. They agreed exactly on 9. The first reviewer agreed with 10 candidate labels and reported 4 ambiguous requests. The second agreed with 8 candidate labels and reported 4 ambiguous requests. Issues included implicit numerical claims in relationship-only questions, conflicting amount and no-quantification wording, and open-ended single-reading questions that did not specify whether to report an observed value. The intervention requires explicit wording and review of fresh contrast cases before scale.

The subsequent 480-row candidate passed the formal, renderer, structural and paired-control checks. Review flagged 59 cross-split row pairs at the character 5-gram threshold, chiefly questions that changed one verb while keeping nearly identical surrounding wording. Two blinded reviewers assessed 39 rows. The first found 5 mismatches with candidate gold and the second found 13. Both identified causal and practical questions that preserved a numerical claim without asking for the number explicitly. The second reviewer also retained analysis intent when a condition in the question explicitly withheld the request. The replacement wording makes the numerical request explicit, identifies the endpoint difference as the sole calculation in causal composites, and treats the unmet precondition as part of what the user asked. The earlier candidate was excluded from full-corpus admission.

The historical overlap screen compared those 480 rows against 3,234 frozen requests. This included 10 exposed A0.2 cases, 2,800 A0.2 TRAIN requests, 280 A0.2 held-out requests, 48 exposed A1 cases and the 96 permitted RES-774 requests. It found zero exact normalized question matches, exact ordered value tuple matches, or normalized word 5-gram matches at the review threshold. The screen read archived requests and regenerated only the frozen synthetic A0.2 inputs for comparison. It ran no A1 calls.

### Qualified pilot

On the first run with the revised phrasing banks, the fixed full-input control scored 50% on the paired joint-claims endpoint, equal to the TRAIN-majority control. The single shortcut redesign restored explicit shared scientific vocabulary for direction while retaining distinct request constructions. The confirmation run passed every registered endpoint. It had 480 requests in 417 scenario clusters, 60 complete contrast pairs across all nine strata, and 23 distinct normalized actions per split. All nine data files reproduced byte for byte. The deployed and minimal prompt maxima were 1,517 and 1,203 tokens, respectively.

| DEV pilot endpoint | Paired rows | Restricted | Full input | TRAIN majority |
| --- | ---: | ---: | ---: | ---: |
| Analysis class, question only | 2 | 100% | 100% | 50% |
| Joint claims, question only | 14 | 78.6% | 100% | 50% |
| Evidence adequacy, observations only | 14 | 100% | 100% | 50% |
| Evidence adequacy, metadata only | 14 | 50% | 100% | 50% |

The full-action control scored 79.2% on DEV at equal scenario-cluster weights, versus 12.8% for TRAIN majority. The analysis-class comparison has one DEV contrast cluster, so that pilot score is an admission check with limited precision. The pilot had zero cross-split exact and registered near matches across 76,032 row pairs. The repeat historical overlap screen found zero matches against the same 3,234 requests. Body mass × scalar relative change was held out of TRAIN and DEV, while both factors occurred separately in TRAIN.

The final blinded sample covered 39 requests. One independent Luna reviewer matched all labels initially. A second independent Luna reviewer rechecked eight differences and agreed on the operative abstention branch and the distinction between endpoint selection and a numerical claim. A supplementary assessment disclosed seeing a generator excerpt during engineering work. Its evidence is retained with that limitation and it does not count toward independent review. The original assessments and rechecks are preserved. The Lean and Python drivers separately checked references, renderer data and projection on all 480 generated rows. [Pilot qualification receipt](../../experiments/a2/pilot-qualification-v4.json)

The initial scale plan could reuse an ordinary TRAIN scenario index in a contrast pair. Both candidate builds were stopped. The allocation now reserves ordinary indices before assigning contrast indices. An independent review and a 750-pair plan test verified the correction. Regeneration with the new allocator reproduced all nine pilot data files exactly, including the blinded sample. The new source hash was sealed before restarting the full builds.

### Scientific curation rule

The 42-row blinded full-corpus inspection flagged two cases for exclusion. A phrase such as “percent difference” does not choose between an initial-value denominator and a symmetric convention. An explicit condition that two readings be comparable requires evidence for their protocol agreement. Two unreported protocols cannot establish that agreement. The latter restriction applies to conditional evidence contrasts. Ordinary identifiable requests can retain semantic intent even when trusted runtime authority refuses them.

The curation step excludes the entire scenario cluster when either condition is unresolved. It applies the same rule to every split and both schema variants, preserves retained bytes, and records the original reason and all removed companions in an item-level ledger. The paired shortcut criteria continue to govern the retained corpus.

## Retained V4 corpus

The two independent builds each produced 6,900 candidate requests. Curation removed 229 requests in 155 clusters, including their contrast companions. The ledger identifies 88 ambiguous percentage requests and 67 unsupported conditional-comparability requests as the initiating cases. Both curated runs reproduced all nine data files, the exclusion ledger and the manifest byte for byte. Lean and Python agreed on all 6,671 retained requests and gold projections. Trusted Python grounded all 334 retained positive conditional evidence cases.

| Split | Requests | Clusters | Complete pairs | Distinct actions | Action entropy, bits | Normalized questions | Word 5-grams |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TRAIN | 5,799 | 5,064 | 685 | 23 | 4.143 | 385 | 2,139 |
| DEV | 581 | 507 | 69 | 23 | 4.140 | 219 | 1,286 |
| DEV-OOD | 291 | 255 | 34 | 23 | 4.135 | 201 | 1,176 |

The corpus contains 5,075 absolute-change targets, 616 identifiable relative-change targets and 980 complete abstentions. Relative change retains the requested analysis, observations and claims with operation `NONE`. Every split represents all four joint claim-presence patterns and covers one through six visible observations. Trusted runtime returned 1,607 grounded results, 4,084 refusals and 980 abstentions. Refusal categories include insufficient statistical authority, unsupported causal and practical claims, and missing required claims. These are runtime outcomes for the proposals. The target remains the independently derived semantic action.

| Split | S-hist prompt p50 / p95 / max | S-min prompt p50 / p95 / max | S-hist target p50 / p95 | S-min target p50 / p95 |
| --- | --- | --- | --- | --- |
| TRAIN | 1,288 / 1,489 / 1,517 | 974 / 1,175 / 1,203 | 76 / 88 | 51 / 63 |
| DEV | 1,289 / 1,492 / 1,518 | 975 / 1,178 / 1,204 | 76 / 88 | 51 / 63 |
| DEV-OOD | 1,289 / 1,493 / 1,517 | 975 / 1,179 / 1,203 | 76 / 88 | 51 / 63 |

Prompt and completion token counts use the pinned SmolLM3 tokenizer. Completion counts include EOS. The two variants share identical user turns, scientific support and claim labels. The minimum format saves 314 input tokens per request from the instruction and tool-schema differences.

### Split isolation and shortcut controls

The retained corpus had zero exact or registered near matches across 5,225,799 cross-split row pairs. Scenario, pair and template families are disjoint. DEV-OOD contains held-out phrasing and retains both body mass × relative change and peak force × relative change. The constituent measurements and relative-change analysis occur separately in TRAIN. The historical comparison found three single-value coincidences with frozen synthetic A0.2 TRAIN requests. Their historical rows lacked the V4 dates and protocol and device identities, and their question text differed. It found no exact or near historical text matches and no multi-reading value overlap.

| Retained DEV endpoint | Eligible rows | Restricted | Full input | TRAIN majority |
| --- | ---: | ---: | ---: | ---: |
| Analysis class, question only | 8 | 75.0% | 87.5% | 50.0% |
| Joint claims, question only | 40 | 100.0% | 100.0% | 50.0% |
| Evidence adequacy, observations only | 60 | 100.0% | 100.0% | 50.0% |
| Evidence adequacy, metadata only | 60 | 50.0% | 100.0% | 50.0% |

The fixed full-input control scored 90.34% normalized full-action exact on DEV, versus 13.51% for TRAIN majority, and succeeded jointly on 61 of 69 contrast pairs. Its most frequent DEV errors affected relationship claims (27 rows), measurement claims (24) and analysis class (20). It missed references on six rows and added spurious references on six. DEV-OOD full-action exact was 74.31%, with 20 of 34 pairs jointly correct. On the descriptive DEV-OOD evidence endpoint, observations-only scored 100% and full input 90.91% across 26 rows. The DEV thresholds were the registered admission comparison.

Applying curation retrospectively to the 480-row qualification pilot left 468 rows. Its split, contrast and diversity checks still passed. The full-input adequacy control scored 91.67% and the observations-only control 100% on 14 rows in six DEV clusters, exceeding the 5-point margin. The prospective candidate pilot had passed before scale. This small retrospective sensitivity and the descriptive DEV-OOD gap are part of the evidence for any later A3 decision. The independently audited retained full DEV corpus meets the registered margins.

### Review and storage

Two independent Luna reviewers inspected 42 blinded full-corpus requests. Both agreed with the gold on all 38 retained review cases. The two disputed cases and their two matched companions were excluded under the same rules used for the complete corpus. The engineering review independently verified the retained file hashes, the unchanged source lines and target IDs, the complete cluster exclusions and the surviving pairs. [Blinded review and dispositions](../../experiments/a2/full-scientific-review-v4.json)

The verified archive is stored on E: and in an owner-only Google Drive folder. The Drive copy was downloaded and compared with the E: archive byte for byte. The retained manifest, audit metrics and exclusion ledger reproduce the qualification and custody evidence. [Manifest](../../experiments/a2/full-manifest-v4.json) · [Metrics](../../experiments/a2/full-metrics-v4.json) · [Exclusion ledger](../../experiments/a2/exclusion-ledger-v4.json)
