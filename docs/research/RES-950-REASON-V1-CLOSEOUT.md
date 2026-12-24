# RES-950: Reason V1 closeout and release decision

Closed 24 December 2026. This report adds no experiment, score or threshold. It
collects the dispositions already recorded by each Reason V1 stage, so the
evidence can be found in one place. Every number below is quoted from the
report named in its row.

## Decision

| Question | Disposition |
| --- | --- |
| Reason engineering readiness (C01–C10) | Complete. [RES-945](../qualification/RES-945-REASON-V1-READINESS.md): GO for the public development pipeline. |
| Can the pipeline train and evaluate a model? | Yes. RES-947 (five trained arms and two eight-update LoRAs), RES-957 (two runs), RES-960 and RES-967 completed training with verified checkpoints and replays. The GPU stages verified their release. |
| Did any adapter improve learned scientific reasoning? | Not demonstrated. No adapter beat the untouched foundation on a registered criterion. |
| Reason V1 candidate | **NO_CANDIDATE.** No candidate was frozen ([RES-948](https://linear.app/alignerr-cmj/issue/RES-948)). |
| Independent qualification | **NOT_ACTIVATED.** [RES-946](https://linear.app/alignerr-cmj/issue/RES-946) is paused, its reserve unopened and unsealed. [RES-949](https://linear.app/alignerr-cmj/issue/RES-949) did not run. |
| Qualified release | **NO_GO.** No model, adapter or dataset is released. |
| Development baseline | The untouched `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`, used in native conversation with the 4,096-token profile. It is a development control, not a qualified model. |
| Action A3 | The historical **PAUSE** stands ([A3 feasibility report](../../projects/action/docs/A3-FEASIBILITY-REPORT.md)). |

RES-950 closes without a pass in C14, the independent one-shot qualification ([RES-949](https://linear.app/alignerr-cmj/issue/RES-949), titled "C14 — Run independent one-shot Reason qualification"), because no qualified release is claimed.
No further Reason V1 recovery experiment is planned. Reason V2 may be proposed
only after the Science track's terminal decision in
[RES-1031](https://linear.app/alignerr-cmj/issue/RES-1031), with its own
prospective plan and authorization.

## What each stage showed

| Stage | What ran | Result as reported | Disposition |
| --- | --- | --- | --- |
| [RES-934](../qualification/RES-934-DEVELOPMENT-CLOSEOUT.md) CPU pilot | Qwen3-1.7B Q8_0, 7 public anchors in 4 clusters, conventional, direct and assisted arms; 14 generations; 1,271.83 s of a 7,200 s CPU ceiling | Worked joint 0/7 direct and 0/7 assisted. The assisted arm made no tool request. | Development closeout. No equivalence claim. |
| [RES-947](RES-947-SUPERVISION-REPRESENTATION-AND-NEXT-EXPERIMENT.md) worked-solution SFT | A counterfactual likelihood test of eight-update answer-only and worked LoRAs; later a six-arm CUDA pilot (untouched Qwen3-1.7B plus five trained arms, 128 updates each), 480 generations | Combined likelihood margins stayed negative: untouched −2.28, answer-only −1.60, worked −1.50. "The negative result stands." Six-arm pilot: final-answer joint 0/80 and counterfactual groups 0/40 in every arm. | Do not scale. The six-arm result is retained only in the private `RES-947-report.json` (below). |
| RES-948 capability recovery v1 | Six arms × 8 public cases, Qwen3-1.7B and Qwen3-4B, two sequential T4 allocations, 5,735.817 s, 2.28 CU | Qwen3-4B showed no net joint win, complete counterfactual pair or correct registered claim or refusal. No arm passed review with a complete correct pair. | NO_CANDIDATE; Qwen3-1.7B retained as the control. Report at unmerged commit `35c9d1c` (below). |
| [RES-957](RES-957-CONVERSATIONAL-SFT-DIAGNOSTIC.md) conversational SFT | Qwen3-4B NF4, rank-16 LoRA, 80 updates on 32 rows, then one corrective run; three T4 allocations, 1.49 CU including the corrective run's 0.73 | Foundation 5/8 vs adapter 3/8 on DEV. Joint discordance 13 vs 1 over 24 shared cases (sign test p = 0.002); severe errors 1/24 vs 6/24. | NO_CANDIDATE. The 512-row curriculum was not built. |
| [RES-960](RES-960-VERIFIER-GUIDED-RECOVERY.md) verifier-guided recovery | Arms A/B/C × 48 cases; 42 rows, rank 16; four T4 allocations, 7,978.5 s, 2.59 CU | Joint A 35–38, B 33, C 34–36. Net C over B 1–3, where at least 4 were required, but that case-count failure depends on an automatic equation scan (3–5 without it). The new-severe criterion failed on a single reply. C was not shown to beat A. | NO_CANDIDATE. Adapter not to be reused as an initialization. |
| [RES-948](RES-948-NATIVE-VERIFICATION.md) native verification | Offline re-audit of RES-960's 144 replies; no inference | Changed none of the 144 replies; net gain on A 0/48. A stricter V3 diagnostic rescored RES-960's joint results to A 27, B 6, C 25 (severe 3, 8, 2). | Retain the untouched native foundation. No candidate freeze. The prepared next screen (`projects/reason/native_prospective.json`, about 0.30 CU) was not run and is not authorized by this closeout. |
| [RES-965](RES-965-SCIENTIFIC-DECISIONS.md) decision probe | 72 native replies, one T4, 1,300.982 s, 0.42 CU; no training | Correct decisions 16, 18 and 15 of 24; of 34 correct decisions, 17 failed the full scientific answer. | Proposed one evidence-conditioned adapter. |
| [RES-967](RES-967-EVIDENCE-CONDITIONED-ADAPTER.md) evidence-conditioned adapter | 288 rows, rank-16 QLoRA, 287 applied updates; one T4, 792 s, 0.28 CU | Fully correct: foundation 7/8, adapter 3/8. Severe errors 1 vs 3. Generated tokens 4,767 vs 615. | Failed the registered screen. NO_CANDIDATE. |

The stages above that state a cost used 7.06 compute units together: RES-948
v1 2.28, RES-957 1.49, RES-960 2.59, RES-965 0.42 and RES-967 0.28. RES-947 and
the earlier RES-948 diagnostics have separate accounting that is not summed
here. No stage recorded a compute purchase.

## Recurring findings

These patterns recur across the stage reports. They are observations from small
development panels, not established causes.

1. **The foundation is a strong baseline.** RES-957: "The foundation already
   meets the absolute TRAIN and DEV thresholds, so only a comparison against it
   can show learning." No adapter was shown to beat its untouched control.
2. **Short targets may compress answers.** In RES-957 a brevity instruction
   alone lowered the foundation from 12 to 7 of 16, which that report calls
   weaker evidence (7 against 2 discordant cases, p = 0.18). In RES-967 the
   adapter generated 615 tokens where the foundation generated 4,767, and
   several adapter replies joined correct arithmetic to a false explanation.
3. **Loss fell without scientific gain.** RES-947 described the reductions in
   teacher-forced target loss as "consistent with learning the serialization
   and the claim phrasing". RES-967's training loss fell from 1.98 to 0.60, yet
   the adapter scored below the foundation on its screen.
4. **Small, templated supervision.** RES-967's 256 decision answers come from
   36 authored explanations. RES-957 trained on 32 rows.
5. **Interface and evaluator confounds.** RES-934's assisted arm made no tool
   request. RES-948 v1 found that the tool interface and token limits confound
   model capability. RES-948's stricter V3 diagnostic lowered RES-960's joint
   scores from 35–38, 33 and 34–36 to 27, 6 and 25, so the evaluator changes
   the numbers materially.
6. **Evaluation limits.** Grading was by AI, usually with one grader per reply,
   and with no human scientific sign-off. Blinding was weak where reply style
   differed (RES-960, RES-967). Provider safeguards left 82 RES-957 replies
   ungraded.

The Science track tests whether the missing ingredient is domain knowledge. That
is a hypothesis, not a conclusion of this study.

## Evidence index

Private evidence is under `~/.local/share/dynamislm-evidence/` and stays outside
Git. Digests are quoted from the stage reports. A `SHA256SUMS` digest is given
where the folder has one.

| Stage | Folder | Key digests |
| --- | --- | --- |
| RES-945 | in Git | C01–C09 tree `0c38c8da`; scripted manifest `b7f5a965…1c3b`; C04 report `54c2146b…bbb2` |
| RES-934 | `~/.local/state/dynamislm/res934/` | Frozen scores and replay `327b9103…e1`; attempt receipt `c545829b…f39` |
| RES-947 | `RES-947-offline-forensics/`, `RES-947-*` | Six-arm report `RES-947-report.json` `f42b5dcf…02101`; plan `46c19823…` |
| RES-948 v1 | `RES-948-public-development/` | Final replay `4695849b0009bcf25814f5db5b22b3a7fe6fcf0f3e1ac835b36594803ca1db06` |
| RES-948 v2 | `RES-948/` | Ledger `67fea2f6…9995`; summary `d384c041…4e78` |
| RES-957 | `RES-957/` | Adapters `3fb19881…36b2`, `fe6be8ed…d12c`; scores `43833463…dfb1` |
| RES-960 | `RES-960/` | Plan `0fa3b4b5…e6a0`; checkpoint `9a3bfa3a…7b64`; adapter `a37e7299…71a6` |
| RES-965 | `RES-965/v1/` | Plan `4a96531f…3b28`; TRAIN `6b43216d…d588290`; `SHA256SUMS` `0748b9ad…8e4c` |
| RES-967 | `RES-967/` | Plan `af00cc69…74c06f8`; adapter `29bb6e09…72d2`; `SHA256SUMS` `94529a039b4a8840f981ddcc8ed3c4af8794b650b8457d8e4246d524ee4a281a` |

Two groups of records are not on `main`, and this closeout does not move them there:

- **RES-947 six-arm pilot.** Its results exist only in the private
  `RES-947-report.json`. The Git report covers the representation study and
  the likelihood test.
- **RES-948 public-development records.** Commit
  `35c9d1c3f4dc5902bb1cca119cda8d2a88259cbe` on the local branch
  `work/res-948-public-inference` holds four reports that are not on `main`:
  `RES-948-CAPABILITY-RECOVERY-V1-CLOSEOUT.md`,
  `RES-948-PUBLIC-DEVELOPMENT-INFERENCE.md` (an interrupted six-arm inference
  run on 24 cases), `RES-948-TYPED-TOOL-DIAGNOSTIC.md` and
  `RES-948-AUTHORITATIVE-EXPRESSION-DIAGNOSTIC.md`, all under `docs/research/`.
  That branch is not on GitHub, so it should be pushed or archived before the
  local checkout is removed.

Not every folder has a `SHA256SUMS` file. The digests above are those the stage
reports quote. This closeout did not re-verify every folder.

## Rights and data

- All Reason V1 training data were synthetic or AI-drafted. RES-967's 288
  answers were drafted by OpenAI `gpt-6.3-astra` (256) and generators credited
  to Claude Opus 5.6 (32). The owner accepted that use for one internal,
  unreleased adapter. Whether provider terms permit it is not determined.
- Each training grant was removed at closeout (RES-960, RES-967). The training
  authority registry holds no grants on `main`.
- Reuse, release or further training on any Reason V1 corpus or adapter needs a
  new decision.
- No protected or reserved material was opened in any stage.

## Cards

No model, adapter or dataset is released, so no model or data card is issued.
The stage reports remain the record. A later release would need RES-946 and
RES-949 qualification and an explicit owner decision.

## Status of related issues

| Issue | Status after closeout |
| --- | --- |
| RES-946 | Paused, not sealed, reserve unopened |
| RES-948 | Development implementation complete; no candidate freeze |
| RES-949 | Not activated |
| RES-959 | Dissemination inventory updated with this closeout |
| RES-1027 | Science B0 starts on `main` after this closeout |
