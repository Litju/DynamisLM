# RES-965 · Evidence-conditioned scientific decisions

## Question and registered scope

Can the untouched model distinguish a sufficient premise from a near miss, and does that distinction survive a full answer? In the [144-reply audit](RES-948-NATIVE-VERIFICATION.md), uncertainty, claim support, grounding and contradictions overlapped. Only one of 21 failed foundation answers remained potentially recoverable by arithmetic alone. Those counts motivated this experiment. They are development observations. The [RES-960 study](RES-960-VERIFIER-GUIDED-RECOVERY.md) and the two previous SFT outcomes stand.

[Linear registration](https://linear.app/alignerr-cmj/issue/RES-965#comment-0d5ae79c) preceded generation. The scope was one personal Colab T4, 60 allocated minutes and 1.50 existing CU, with no purchases. One-shot reservation, 37-minute normal work window, 41-minute independent watchdog and shutdown retries leave time for release. No training, adaptation, qualification or protected cases. The earlier annotation-only manifest was excluded.

**Source** `05e50c9e05bd8969270439514d82808bcc9d7503` on accepted `609ecf95d7f5664bfb94ad371aa00fe5dde23e7f`. The archived tar contains the unchanged RES-960 worker, slot decoder, runtime and public user messages. The pinned Qwen/Qwen3-4B-Instruct-2507 revision is `cdbee75f17c01a7cc42f958dc650907174af0554`. Native sampled chat uses the registered 4,096 generated tokens including 384 reserved, both stop IDs and the registered per-position streams. A1 and A2 see byte-identical ordinary questions in the same order with seeds 960 and 961. B shares 960 and gets the same evidence but only the core question, decisive reason and short-answer request. It has no full-answer score.

| Frozen file | SHA-256 |
| --- | --- |
| plan.json | `4a96531fac3f87bf2ed9a22a1618ee8017cd21b25a0bb44769cd8c2488cf3b28` |
| dispatch.tar | `38fee660d80dedab3eb6046783f107b82b209f17ab68799012a3cfce26270227` |
| references.json | `0d5ca017115be514a84883fff1c31964a91f3793e030d1d089a1558af489c3c3` |

## Why these contrasts

- [AbstentionBench](https://arxiv.org/abs/2506.09038) motivates charging both unwarranted answers and needless refusals. [QuestBench](https://deepmind.google/research/publications/121987/) motivates specifying what additional observation would resolve a limitation. The useful partial result stays required.
- [Contrast sets](https://aclanthology.org/2020.findings-emnlp.117/) motivate changing one decisive premise, scoring both siblings and keeping whole generator lineages together. The panel changes conditions such as calibration cycle, clock-error dependency, and co-intervention allocation. Acceptance can change while the displayed number stays fixed.
- [OpenMathInstruct-2](https://arxiv.org/abs/2410.01560) motivates diversity and a concise worked format. A larger pile of self-generated replies would repeat the teacher-selection problem. [Learning from Mistakes](https://arxiv.org/abs/2310.20689) motivates explicit scientific foils and explanations of the defect.
- [Grounded verifiable rewards](https://arxiv.org/abs/2506.15522) motivates separate evidence, validity and refusal measures. [RLVR capability analysis](https://arxiv.org/abs/2504.13837) motivates tracking observed coverage across seeds separately from single-response reliability. Two samples cannot establish a capability ceiling.
- [DPO](https://arxiv.org/abs/2305.18290) requires justified preferences. A sibling answer can contain correct statements even when it reaches the wrong decision. Treat rejected decisions as diagnostic material, never automatic preference labels. No RL run follows from this probe.
- [Action feasibility](../../projects/action/docs/A3-FEASIBILITY-REPORT.md) motivates a conventional baseline and a separate new-severe-error veto. Its action-selection percentages do not pool with conversational outcomes.

## Measurement

Independent AI review of the public references found a distinction between an unknown maximum and a lower bound, clarified population identity, and replaced two near-duplicate pivots before dispatch. Each full target binds one signed numerical endpoint with role, unit, tolerance, assumptions, decision, counterfactual foil, missing evidence and a reference procedure. Reference and output text never enter the model together. Use of these original synthetic tasks confers no empirical measurement or claim authority.

The decision evaluator reuses the V3 visible quantity, exact arithmetic and scientific review boundaries. A decision needs the right conclusion and decisive reason. Full credit additionally requires correct number and role, support, method and scientific limitations across the visible answer. A numerical match cannot clear a wrong grounding, claim, refusal or contradiction. Missing and unresolved joint grades contribute zero and one to the lower and upper bounds. Truncation fails delivery. Uncertainty estimates resample family means with 2,000 replicates and seed 965. Each of 12 families has two members and counts once for pair success.

H4 has precedence for an ambiguous task or reference. Complete, assessable discordant native decisions count as H1. Two failed native decisions with a successful isolated decision count as H2, and failure on all three counts as H3. Also count failures of full answers with correct decisions. These are observable patterns. Prompt, sampling and explanation length can all matter. No inference about hidden reasoning or absence of learned ability follows.

## Prospective full-answer comparison

The pre-output design is reproducible as sorted JSON from `decision_comparison.proposal()` using `recovery_pilot._json`. SHA-256 `80f2d86d2a2fd6a1b9eec05350151cfca234ad399650abbdce74ab64a693a1ec` binds the two cohorts, references, order, model and criteria. The four screening families and twelve comparison families differ from the capability probe. An independent AI reviewer recomputed all 56 primary quantities. Review led to precise exit-direction wording, independent force estimates with measurement error, explicit enrollment, and branch-specific foils.

Both A and C use the ordinary user message, pinned base, native template, seed 960 and identical 4,096-token delivery. C differs by one new final adapter only. The deployed interface is unchanged, so a separate prompt arm would duplicate A. Screen the one end checkpoint on eight new questions. Require known grades and severity, all C responses complete, at least four joint C passes and no newly severe case. A failed screen ends the experiment.

On 48 held-out questions, require at least four net additional joint passes, two net additional both-correct pairs, gains in at least three independent families, zero newly severe cases and no net joint loss on twelve retention questions across reversal, apex timing and unit scaling. Missing grades block progression. Report family differences and cluster intervals. Short decision classification cannot satisfy this gate. The comparison is exploratory and requires separate approval. It does not select a confirmatory candidate.
