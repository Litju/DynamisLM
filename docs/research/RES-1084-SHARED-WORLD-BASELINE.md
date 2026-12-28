# RES-1084: Shared elite-football development environment and matched native baseline

**Experiment complete, 28 December 2026. Decision `INCONCLUSIVE`.** The
[full scientific report](#11-completed-native-comparison) covers 144 generations.
Section 10 preserves the original failed attempt. Its partial findings and
provisional recommendation predate the separately authorized continuation.

## 1. Program context

On 27 December 2026, DynamisLM returned to the sealed
[V2 scientific constitution](../architecture/SCIENTIFIC_CONSTITUTION_V2.md): a specialized
scientific LM operating within a fictional, explicitly synthetic elite men's senior first-team
top-division professional association-football club.

Closed prior results are preserved unchanged:

- **Science V1:** `VETOED / NO_CANDIDATE` ([RES-1030](RES-1030-SCIENCE-B3.md)); the first
  adapter lost 3 of 24 general probes and its benchmark comparison did not run.
- **Reason V1:** `NO_CANDIDATE / NO_GO` ([RES-950](RES-950-REASON-V1-CLOSEOUT.md)).
- **Action A3:** feasibility complete, scaling `PAUSE`.
- **Untouched foundation retained:** `Qwen/Qwen3-4B-Instruct-2507` at
  `cdbee75f17c01a7cc42f958dc650907174af0554`.

## 2. Asset-to-capability map and V2 coverage matrix

Generated directly from the live RES-71 inventory and Action V3 / Reason tool surfaces via:

```bash
uv run python -m projects.football inventory --format md
```

- **Constitution:** `2.0.0`
- **RES-71 registered operations:** **100** (`IMPLEMENTED=81`, `DEFERRED=8`,
  `REPRESENT_BUT_DO_NOT_COMPUTE=7`, `REJECTED=3`, `HISTORICAL_REPLAY_ONLY=1`).
- **RES-71 unresolved/refusal entries:** **23**.
- **Action V3 (`submit_scientific_action_v3`):** **4** exposed operation IDs; **1** currently
  dispatchable (`longitudinal-absolute-change-v1@1.0.0` via `SCALAR_ABSOLUTE_CHANGE`).
- **Reason tools (`projects/reason/inference_tools.py`):** bounded scalar `calculate` plus
  RES-69 absolute change when authorized.
- **Reused infrastructure:** RES-59-64, RES-69-71 (`src/dynamislm/`),
  `projects/action/contracts/a02_v3_contract.py`, `scripts/a03_scientific_admission.py`,
  `projects/reason/inference_tools.py`, `projects/science/` (`quantities`, `retention`,
  `bank/sources.json`), `projects/harness/` (`DYNAMISLM-CHARTER-1`), and `skills/`.
- **RES-683 inspection (`DynamisBench-Soccer`):** in `Backlog` with no implemented code and
  includes V2 non-goals (academy PHV maturation, injury surveillance); no dependency or
  duplication.

| V2 domain | Status | Model-Exposed | Engine-Only | Uncomputed/Refused |
| --- | --- | ---: | ---: | ---: |
| population/source authority | `QUALIFIED` | 0 | 2 | 0 |
| football world/context | `QUALIFIED` | 0 | 4 | 1 |
| ingestion/qualification | `QUALIFIED` | 0 | 3 | 1 |
| external load / GNSS / optical | `QUALIFIED_WITH_EXPLICIT_DEFERRED` | 2 | 1 | 2 |
| CMJ | `QUALIFIED_WITH_EXPLICIT_DEFERRED` | 0 | 24 | 3 |
| strength / IMTP / VBT | `QUALIFIED_WITH_EXPLICIT_DEFERRED` | 0 | 12 | 4 |
| sprint / maximum velocity / COD / RSA / 30-15 IFT | `QUALIFIED_WITH_EXPLICIT_DEFERRED` | 0 | 12 | 6 |
| DJ / bench throw / medicine-ball throw | `QUALIFIED_WITH_EXPLICIT_DEFERRED` | 0 | 9 | 5 |
| longitudinal statistics / reliability / error | `QUALIFIED_WITH_EXPLICIT_DEFERRED` | 2 | 12 | 17 |
| cross-source comparability | `QUALIFIED_WITH_EXPLICIT_DEFERRED` | 0 | 1 | 2 |
| analysis capability | `QUALIFIED_WITH_EXPLICIT_DEFERRED` | 1 | 5 | 5 |
| claim authority | `QUALIFIED_WITH_EXPLICIT_DEFERRED` | 0 | 0 | 2 |

All 12 fixed V2 performance-testing families are cataloged in `projects/football/inventory.py`
and populated with explicitly synthetic world observations in `projects/football/world.py`:
CMJ, DJ, IMTP, Squat/VBT, Bench Press/VBT, Bench Press Throw, Medicine-Ball Throw, Short
Linear Sprint/Acceleration, Maximum Sprint Velocity, 505 COD, 30-15 IFT, and RSA.

## 3. Shared fictional elite-football world (`projects/football/world.py`)

```bash
uv run python -m projects.football world --summary
```

- **Version / origin tag:** `RES1084-WORLD-1.0.0` /
  `SYNTHETIC_EXAMPLE_NOT_EMPIRICAL_ATHLETE_DATA`
- **World digest:** `sha256:f55a4be677f1c4bf8733834ecae7c747a0598183804701f1e59158ba6a3345dd`
- **Club / team / season:** fictional `FC Valen` first team, `2026/27`,
  `TOP_DOMESTIC_DIVISION`
- **Scale:** 6 athletes (GK, CB, FB, CM, W, CF), 11 sessions (standard microcycle + congested
  3-match-in-7-days week with deterministically derived `MD-4`/`MD-2`/`MD-1`/`MD`/`MD+2`
  labels), 22 observations across 13 family buckets (12 testing families + external load),
  2 preserved missing/cancelled sessions (never imputed).
- **Population & origin discipline:**
  - `canonical_first_team`: `CANONICAL_EMPIRICAL_TARGET` (hypothetical gate check only).
  - `synthetic_world`: `CANONICAL_ELIGIBILITY_FAILED` (enforces `src/dynamislm`'s invariant
    that `SYNTHETIC_DETERMINISTIC` records never carry a canonical empirical source decision).
  - `academy_u19` and `university_metrology`: `CANONICAL_ELIGIBILITY_FAILED`.
  - `vague_elite`: `UNRESOLVED`.

## 4. Fresh development cases and contamination audit (`projects/football/cases.py`)

```bash
uv run python -m projects.football cases --audit
```

- **24 fresh cases** in **12 matched counterfactual pairs** across **6 independent structural
  families** (12 independent clusters `C01`-`C12`):
  1. `cmj_method_comparability` (`P01`, `P02`): same-device force-plate change vs cross-device
     jump-mat; distractor exclusion vs cancelled session.
  2. `external_load_thresholds` (`P03`, `P04`): RES-64 relative distance (`m/min`) vs GNSS
     (`>5.5 m/s`) vs optical (`>21.0 km/h`); same-provider GNSS distance change vs proprietary
     PlayerLoad equation refusal.
  3. `change_vs_error_and_meaning` (`P05`, `P06`): change beyond vs within MDC95 (`TE = 0.010 m`);
     LEVEL_0 IMTP description vs fatigue/injury diagnosis & coaching refusal.
  4. `causal_and_confounds` (`P07`, `P08`): congested-week descriptive change vs causal claim;
     within-athlete estimand vs cross-sectional between-athlete correlation extrapolation.
  5. `population_and_evidence_scope` (`P09`, `P10`): indirect metrology source vs academy U19
     norms; verified 6-clause canonical source vs vague `"elite soccer players"` quarantine.
  6. `multi_family_and_missingness` (`P11`, `P12`): RSA `S_dec` outcome vs deferred CMJ RFD;
     4-row temporal/metric subset selection vs missing target date preservation.
- **Deterministic verification:** every numeric gold is computed by live `src/dynamislm`
  functions (`calculate_absolute_change`, `calculate_relative_distance`,
  `build_statistical_support`). Every tool-arm gold V3 action is verified through
  `scripts.a03_scientific_admission.submit_scientific_action_v3`.
- **Contamination audit:** 24 cases checked against 144 exposed historical items
  (RES-1027 `groups.json`, A0/A1 cases); **0 ID collisions**, **0 high-overlap matches**,
  `max_jaccard = 0.26`, `passed = true`.

## 5. Matched 2x2 design, scoring, and calibration (`projects/football/scoring.py`)

Four arms share identical prompts, foundation revision, and generation config
(`seed=1084`, `budget=3072`, `temperature=0.7`, `top_p=0.8`, `top_k=20`), differing only in
the intervention:

- **`A_native`:** direct native inference.
- **`B_evidence`:** deterministic BM25 retrieval over the rights-cleared evidence store
  (`projects/football/evidence.py`, citation-only metadata from `projects/science/bank/sources.json`
  plus repo-authored V2/RES-64-71 specs; strictly separated from `oracle_passages`).
- **`C_tools`:** V3 tool-call interface (`submit_scientific_action_v3`) backed by real
  deterministic admission and execution (`scripts/a03_scientific_admission.py`).
- **`D_combined`:** retrieved evidence plus registered V3 tools.

Scoring separates intent, retrieval recall / evidence grounding, applicability/comparability,
operands, tool parse/action/admission/unauthorized dispatch, signed unit-aware endpoint check
(reusing `projects/science/quantities.py`), claims/refusals, severe errors, completion,
retention (`projects/science/bank/retention.json`), and tokens/elapsed time. Each row reports
`audit_status` (`HARD_MECHANICAL` vs `UNRESOLVED_NEEDS_HUMAN_AUDIT`), so automated checks never
imply human approval or qualification.

Calibration controls (`run_calibration_controls`):

- **6 paraphrased positive controls** (no exact-prose requirement): **6/6 passed**
  (`sensitivity = 1.0`).
- **10 planted severe-error negative controls** (wrong value, wrong unit, negated numeric
  endpoint, invalid cross-method pooling, false causal claim, false agreement claim,
  non-canonical population as canonical, unsupported fatigue/injury diagnosis, fabricated vendor
  formula, fabricated missing data): **10/10 caught** (`specificity = 1.0`).

## 6. Verified CLI CPU rehearsal, interruption recovery, and replay

Executed through the real `projects.harness.runner.Run` + `LocalRuntime` subprocess runner
outside the repository worktree:

```bash
CPU=$(mktemp -d)/res1084-cpu-rehearsal
uv run python -m projects.football rehearse --out-dir "$CPU" --test-interruption
uv run python -m projects.football replay --run-dir "$CPU"
```

- **Charter SHA-256:** `d8d24aa7209866f6fa344c5de83494b8a9d41ebdd37eedf218ce32f81e35715f`
- **Decision:** `ENGINEERING_READY` (`arm_d_joint_rate = 1 >= 0.0`)
- **Replay matches:** `true` (exact digest and decision match)
- **Interruption & recovery:** `true` (`inference.0` simulated interruption recorded as
  `INTERRUPTED`, recovered cleanly on retry as `inference.1`)
- **Open attempts:** `0`
- **Compute charged:** `0.0 units`, `8.72 s`, `2` CPU rehearsal allocations.
- **Fixture rehearsal metrics (using `FIXTURE_CONTROL_ONLY` grades, never human approval):**
  `arm_a_joint_rate=1.0`, `arm_b_joint_rate=1.0`, `arm_c_joint_rate=1.0`,
  `arm_d_joint_rate=1.0`, `pairs_d_both_correct=12`, `retention_rate=1.0`,
  `calibration_passed=1.0`, `contamination_audit_passed=1.0`, `severe_error_total=0`,
  `severe_error_delta_d_minus_a=0`, `unauthorized_dispatch_total=0`, `unresolved_rate_max=0.0`.
- **Per-case & per-axis diagnostics:** written to `diagnostics.json` alongside `metrics.json`
  (includes all 6 paired contrasts, 6-family sensitivity bootstrap, literature-vs-spec retrieval
  recall, and exact 12-case tool-eligible subset).

### Pre-GPU review disposition (on `253dfa0`)

Every concrete finding from the Linear pre-GPU review comment (`c3d43652`) is fixed on this branch:

1. **Tool-result delivery & V3 prompting (`worker.py`):** `_execute_tool` now serializes
   `Admission.result` (computed value/unit/estimator/support hash), `execution_authorized`,
   `operation_executed`, `claim_authority`, and `bound_observations`, retaining `turn1_text`.
   All 4 arms render identical `v3.visible_request(...)` observations with neutral framing;
   tool arms include the full `v3.build_tool_schema()`. Verified with a stub-model native test
   asserting Turn 2 receives `+0.032 m` with zero reference leak.
2. **Single-load batched native worker & real Colab path (`worker.py`, `comparison.py`, `cli.py`):**
   One `inference` stage loads Qwen3-4B once, runs 19 batches (`batch_size=8`), persists JSONL
   incrementally, respects the stage deadline, and provides `launch`/`start` + CLI `run-native`
   through `projects.harness.colab.ColabRuntime` (exits `2` when `GPU_NOT_AUTHORIZED`).
3. **Scoring boundary & strict retention (`scoring.py`):** ungraded replies remain
   `semantic_status="UNRESOLVED"` and `joint_correct=False`; added `FALSE_AGREEMENT_CLAIM`
   (blocking the exact `P09A` false reply repro), negated numeric rejection, set-only V3
   normalization, separate literature (`EV-SRC-*`) vs spec recall, and strict
   `projects.science.scoring.check_retention`.
4. **Contrasts & decision semantics (`scoring.py`, `comparison.py`):** fixed `D - B` vs `D - C`
   labelling, reports all 6 contrasts plus 6-family sensitivity, and replaced `D >= 0.5` with
   veto/inconclusive/harm/paired-contrast decision rules.
5. **Complete bindings & fail-closed validation (`comparison.py`, `cases.py`):** data hashes
   cover world, full cases, evidence store, retention, and historical contamination corpus;
   bindings include dynamic native modules and JSON inputs; `_validate_outputs` rejects missing,
   duplicate, or foreign IDs and missing tool traces; `audit_no_historical_overlap` fails closed.
6. **`PROGRAM.md`:** moved the stale 26 December Science-first paragraph into an explicitly
   historical subsection.

## 7. Original single-allocation Colab T4 inference proposal

```bash
uv run python -m projects.football proposal --format md
uv run python -m projects.football charter --mode colab-proposal --out /tmp/res1084-proposal.json
# After owner authorization is recorded in authorization.gpu:
uv run python -m projects.football run-native --out-dir ~/data/dynamislm/res1084-native-v1 --charter /tmp/res1084-authorized.json
```

- **Charter:** `EXP-RES1084-QWEN3-4B-2X2-1`
  (`92509e01cbb39f8993fbc5391c95191c42a44953161d4611e37ddb30e51475cd`)
- **Foundation:** `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554`
- **Workload:** **144 generations** across **19 batches** (`batch_size=8`), **1 model load**:
  `A_native=24`, `B_evidence=24`, `C_tools=24+12`, `D_combined=24+12`, `retention=24`.
- **Proposed envelope:** **1 allocation**, `1x Colab T4` (inference-only, no training),
  estimated **24-38 min** (stage window `3600 s`, cap `4500 s`), estimated **0.8-1.5 CU**
  (cap `2.5 CU`, `max_rate = 2.0 CU/hr`, `purchase = false`).
- **Preflight blockers:** `['GPU_NOT_AUTHORIZED']`
- **Status:** **`AWAITING_CONSOLIDATED_OWNER_APPROVAL`**

## 8. Selecting the next fine-tuning intervention from the baseline

Once the approved 2x2 baseline runs:

1. If `B - A` is large and `D` solves most cases, prioritize evidence retrieval/grounding
   before weight updates.
2. If `C - A` is large while `A` makes arithmetic/selection errors, target V3 action/operand
   selection and tool-mediated computation (preserving Python authority).
3. If `D` still fails on refusal/claim/comparability/causal cases with evidence and tools
   present, design one targeted, matched fine-tuning intervention against untouched and modular
   controls, with general retention monitored during training (preventing the RES-1030 failure
   mode).
4. If rubric or authority defects explain errors, fix those deterministically before any
   training spend.

## 9. Native decision procedure after PR #125

Freeze the current proposal with the owner's exact grant and check it with
`uv run python -m projects.harness check "$CHARTER"`. Use a fresh external run directory.
The native worker honors both stop IDs in the pinned generation configuration
(`151645`, `151643`). It writes each C/D first-turn batch and its admission receipts to
the corresponding `.turn1.jsonl` before synthesis. The final worker receipt also
covers those files and the runtime inventory.

```bash
uv run python -m projects.football run-native --out-dir "$RUN" --charter "$CHARTER"
uv run python -m projects.harness status "$RUN"
# After verified release, independent calibration and review
uv run python -m projects.football finalize --run-dir "$RUN" --grades "$GRADES"
uv run python -m projects.football replay --run-dir "$RUN"
```

Generation leaves the decision open. Give two independent judges the questions
and rubric plus `controls.json` first. Each labels ten sound replies and ten
planted errors. Require severe sensitivity ≥0.85 and sound specificity ≥0.90.
Only then grade `packets.json`. Opaque keys bind the charter, arm, case and
SHA-256 of the exact answer. Visible passages or answer content may reveal treatment.

The review bundle is a JSON array of two sheets. Each holds a distinct `reviewer`,
`calibration` keyed by control (CORRECT, SEVERE or UNKNOWN), and `grades` keyed by
packet. Each grade repeats its packet_id, reviewer and case id, with the Science
verdict, key_points and severe fields. Grounding requires a retrieved passage_id
and an exact claim excerpt in a `grounding` object. Use false for no supported
link and null for unknown or inapplicable. Report agreement on the supporting
passage separately from retrieval recall. This cannot prove causal use of a note.

Both judges must credit the answer. Partial and incorrect both fail. Disputed
correctness or severity remains unresolved. Count the union of mechanical and
jointly confirmed severe rows once per reply. Apply the charter's original
ordered rules, including retention and unauthorized-dispatch vetoes. The
review is preliminary AI evidence and cannot establish human qualification.

## 10. Native scientific report

### What the run established

The frozen primary question remains **inconclusive**. The worker stopped at
the deadline between C batches. The harness recorded one `FAILED` attempt,
verified release and no decision. There is no final worker receipt. The results
below describe retained outputs only. No missing cell was imputed, no failed
attempt was retried and no result was promoted.

The 24 matched cases in A and B show little reliable separation. Both arms
frequently gave a correct number or refusal followed by unsupported reasoning.
Adding notes did not prevent the two clearest cross-method errors. C provided
one complete non-tool answer and seven first turns. D and all 24 retention
probes are missing. Tool benefit, interaction, retention veto and the registered
D minus A decision are therefore unknown.

### Evidence and uncertainty

Two independent AI reviewers each identified all 10 planted severe errors and
all 10 sound controls before seeing the 49 final replies. Each read the same
rubric and opaque packets. Passage visibility and answer wording could disclose
treatment. The sound examples reused reference prose, and shared model biases
can survive reviewer agreement. No human-corrected accuracy is available.

| Descriptive outcome | A direct | B evidence |
| --- | ---: | ---: |
| Finished replies | 24/24 | 24/24 |
| Mechanical pass | 21/24 | 20/24 |
| Verified numeric endpoints | 9/11 | 10/11 |
| Both reviewers judged correct | 4/24 | 5/24 |
| Both judged partial | 13/24 | 13/24 |
| Disputed correctness | 3/24 | 3/24 |
| Joint credit under frozen checks | 2/24 | 4/24 |
| Possible joint count across disputes | 2–5 | 4–6 |
| Both members of pair credited | 0/12 | 0/12 |
| Mechanical severe flags | 3 | 4 |
| Both reviewers confirmed severe | 4 | 2 |
| Union of severe rows | 7 | 5 |

The reviewers agreed on severity for all 49 answers and on correctness for 43.
A passed P03A and P08A. B passed P02A, P03A, P10A and P11B. The observed B
minus A difference was **+8.3 percentage points**. The descriptive 95% bootstrap
interval was −8.3 to +25.0 points across 12 matched pairs and −8.3 to +20.8
across six structural families (2,000 draws, seed 1084). Both include zero.
These intervals count confirmed joint successes and leave disputed replies
uncredited. Assigning disputed answers either way gives a separate range of
−4.2 to +16.7 points. The cases come from one synthetic world.

B retrieved all required passages on 9/24 cases. Mean required-passage recall
was 56.25%, with 54.35% for specifications across 23 cases and 100% for the
single literature case. On all 24 replies the reviewers linked at least one
claim to the same supplied passage. They picked a required passage in 17/24
and the same verbatim excerpt in 16/24. Some links were tangential, including
a tracking-system claim on a jump question (P01A). Local support does not establish
support for the whole answer or show that retrieval caused the claim.

### Why replies failed

- **Applying a comparison boundary.** Five of the six jointly confirmed severe
  replies across A and B asserted a change or subtracted incompatible readings
  (A P01B, P02B, P03B
  and B P01B, P03B). Examples include calling a force-plate to mat difference
  a jump gain and comparing running distances across tracking systems and
  thresholds. B sometimes stated the restriction and performed the forbidden
  subtraction in the same answer. The remaining severe reply, A P11A, inferred
  physiological fatigue from a performance decrement.
- **Unsupported additions.** Both reviewers graded 26/48 A/B replies partial.
  Examples include inferring practical insignificance from a change below the
  detectable threshold, inventing population criteria and confusing measurement
  identity with athlete identity. B P09A also rejected valid indirect methods
  evidence by applying empirical population requirements.
- **Instrument errors.** Inspection found misleading triggers on all seven
  mechanical severe flags. A/B P06B echoed a diagnosis request before refusing
  it. B P01A and P03B negated direct comparability. B P03B independently
  contained a genuine cross-method subtraction, counted once in the union.
  A P07A expressed a reduction in words, A P12A used an en dash for minus,
  and B P07A used a correct signed decrease. For the last one a normalized
  quantity offset landed on unrelated negation in raw Markdown. Preserve the
  frozen counts. Test quotation, negation, direction and span alignment on
  fresh controls before the next study.
- **Tool interface.** Of C's first eight cases, seven exposed a tool. Six
  replies named the requested function. Only P02A parsed, matched the action
  and operands, reached admission and executed. The registered result was
  +0.032 m. No unauthorized execution occurred. Missing or malformed wrappers,
  invalid JSON and free prose accounted for the other six refusals. None reached
  synthesis, so binding a final answer to a returned value is unobserved.
  P03A had no tool and repeated A’s credited answer. The other 16 C cases never started.

### Allocation and reproduction

The original estimate underestimated the time to decode the longest reply in
each batch. The one Tesla T4 loaded the pinned untouched foundation once in
NF4 with FP16 compute. All 56 saved generations reached a stop token. Sequences
in one batch advanced together. In C, one 1,884-token answer shared a batch
with seven much shorter replies. The deadline check ran before the next batch.
Intermittent connection losses recovered. The worker log records the timeout.

| Output | Batches | Generations | Input tokens | Output tokens | Generation seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 3 | 24 | 7,434 | 21,043 | 1,079.6 |
| B | 3 | 24 | 18,318 | 25,959 | 1,586.5 |
| C first turn | 1 | 8 | 8,910 | 3,374 | 635.3 |
| Total | 7/19 | 56/144 | 34,662 | 50,376 | 3,301.4 |

The 3,600 s worker window included setup and reserved 240 s for closing.
A batch already running crossed the worker cutoff. The harness recorded
3,738.002 s including allocation and teardown under a 4,200 s hold and 4,500 s
cap. The provider balance moved from 200.00 to 198.68 CU. At 1.32 CU/hour the
harness charged the larger elapsed-time estimate of **1.370601 CU** against
2.5 CU. Both inventories were empty afterward. No purchase, training or
protected reserve access occurred.

The [reviewed execution commit](https://github.com/Litju/DynamisLM/commit/2d6c1ae9ee6e8c6232669330b00fc2ea4a13f11d)
passed [hosted CI](https://github.com/Litju/DynamisLM/actions/runs/52195154781),
183 local tests and an interrupted CPU rehearsal with exact replay. Its mock
native controller completed all 19 batches, rejected a stale grade, counted a
review-only severe error and replayed the sole decision. That control is
separate from the native attempt.

| SHA-256 binding | Digest |
| --- | --- |
| CPU rehearsal charter | `f0488147143303e212e06f2f580693025ce5f7dfc3c87022b665134dfd14fe5e` |
| Authorized native charter | `8590762e623de395803b5f4e862154f60ef7c0f4620a0de9c9716bbb4caf0f7a` |
| Dispatch archive | `03c5885cb749cb3865c2528e6c85f8d5dd83b82df76af8b783fe9b6391fef078` |
| Review sheets | `4dd0bffafdc6b636285018d9ef82de1e99b9d2ff9737944cbb482081af25ccdd` |
| Descriptive audit | `bccce8be2a9bbe61623539194b430bace449d10a714789a765dc59c775f2ba0a` |
| External audit script | `0375efdc9a6c33307d2316dcd4772337179495d6441b185bfaaa69e140f7a620` |
| Ledger after attachments | `689a5ec77dc78c3b1ed02563f5e6465848da28c42fda66c0178e14d96d1a8976` |

From the bound checkout with the retained external directory, reproduce the
descriptive scores using the attached audit script. It checks the failed attempt,
dispatch, ledger artifact digests, tool traces and calibrated grades, then compares
the recomputed bytes against the attachment. Reproduction passed. The complete
experiment's `finalize` and `replay` commands do not apply to this attempt.

```bash
D="$HOME/data/dynamislm/res1084-execution"
uv run python -m projects.harness status "$D/native"
cmp "$D/partial.py" "$D/native/reviews/partial.py"
PYTHONPATH="$PWD" uv run python "$D/partial.py" replay
```

### Next learning hypothesis

After repairing the evaluation instrument prospectively and obtaining a
complete baseline, test **one targeted intervention on measurement comparability**.
Use fresh, lineage-separated matched examples where only device, estimator,
threshold or bridge support changes. Teach the model to request an authorized
change for compatible observations and to retain both observations without
subtraction otherwise. Include answerable twins to expose blanket refusal.
Keep the existing deterministic operation and admission rules. Compare against
untouched and modular controls, track paired success and severe claims, and
monitor retention. The partial run cannot rank this intervention against tool
training. A new execution needs a freshly costed charter and owner grant.

## 11. Completed native comparison

### Decision

**INCONCLUSIVE.** The combined arm earned joint credit on 5/24 answers versus
2/24 for native inference, a difference of +12.5 percentage points. Nine of 96
answers had unresolved correctness. The maximum arm rate was 3/24, so the
frozen unresolved-judgment rule fired before benefit or harm could be assessed.
The harness recorded one decision and reproduced the metric bytes and decision
on replay. There is no candidate or qualification claim.

### Matched results

| Outcome | A direct | B evidence | C tools | D combined |
| --- | ---: | ---: | ---: | ---: |
| Finished scientific replies | 24 | 24 | 24 | 24 |
| Mechanical intent check | 24 | 24 | 18 | 22 |
| Mechanical pass | 21 | 20 | 12 | 15 |
| Numeric endpoint verified / 11 | 9 | 10 | 8 | 10 |
| Both reviewers correct | 4 | 5 | 3 | 6 |
| Unresolved | 3 | 3 | 2 | 1 |
| Joint successes / 24 | 2 | 4 | 3 | 5 |
| Joint range across disputed grades | 2–5 | 4–6 | 3–5 | 5–5 |
| Both members correct / 12 pairs | 0 | 0 | 0 | 0 |
| Joint successes on 12 tool-eligible cases | 0 | 2 | 1 | 3 |
| Mechanical severe flags | 3 | 4 | 3 | 1 |
| Both reviewers severe | 4 | 2 | 2 | 2 |
| Severe union, once per reply | 7 | 5 | 5 | 3 |

All 24 general retention probes finished and passed. Separate inspection of
the final answers agreed, including self-corrections on R18 and R20. This is
a small exposed probe set on an untouched model. No training occurred.

The table below gives percentage points and 95% bootstrap intervals from
2,000 matched resamples with seed 1084. The family analysis keeps each of six
structural families together. Disputed answers receive no joint credit in these
estimates. The ranges above separately vary disputed grades while retaining
mechanical checks. Neither analysis corrects for shared reviewer bias.

| Contrast | Estimate | 12 pairs | 6 families |
| --- | ---: | ---: | ---: |
| B − A | +8.3 | −8.3 to +25.0 | −8.3 to +20.8 |
| C − A | +4.2 | 0 to +12.5 | 0 to +12.5 |
| D − B | +4.2 | −8.3 to +16.7 | −8.3 to +16.7 |
| D − C | +8.3 | −12.5 to +25.1 | −8.3 to +33.3 |
| D − A | +12.5 | −4.2 to +29.2 | −8.3 to +33.3 |
| D − C − B + A | 0 | −20.8 to +16.7 | −20.8 to +16.7 |

### Mechanisms and limitations

**Incompatible comparisons dominated severe judgments.** Both reviewers
identified 10 severe replies. Nine involved comparing incompatible readings,
including P01B and P03B in every arm, and P02B in A. The other was A P11A's
physiological inference. These are repeated failures on a few cases in one
synthetic world. In D P01B the model identified the device and estimator
mismatch, cited the bridge requirement and refused, yet still subtracted the
readings. The reviewers counted that as severe even with the caveat. A correct
denial at the end can coexist with an unsupported calculation earlier.

**Evidence often supported a side claim.** B and D each achieved mean required
recall of 56.25% (54.35% specifications across 23 cases, 100% literature on
one case). Reviewers linked a claim to the same supplied passage on 24/24 B
and 20/24 D answers. Two D links were unresolved. In both arms 17 links
involved a required passage. These are local judgments of support, with no
proof the model used the passage to reach its conclusion. Both reviewers
graded 51/96 replies partial, often for an unsupported addition or a missing
distinction despite a correct central value.

**Tool failures arose mainly before execution.** Twelve cases exposed the V3
interface per tool arm. Five called for computation and seven for abstention.

| Tool check | C | D |
| --- | ---: | ---: |
| Named function in first turn | 10 | 12 |
| Valid parse | 2 | 8 |
| Invalid proposal | 10 | 4 |
| Observation set matched, including empty sets | 9 | 8 |
| Trusted admission RESOLVED | 1 | 7 |
| Exact action and expected outcome | 1 | 4 |
| Correct explicit abstention | 0 | 1 |
| Authorized and executed / 5 | 1 | 3 |
| Final value and unit matched executed result | 1/1 | 3/3 |
| Unauthorized dispatch | 0 | 0 |

The four executed results were C P02A and D P01A, P04A and P12A. A resolved
request can still fail claim authorization. A function mention can be prose,
and matching observation IDs cannot validate malformed syntax. D P02A claimed
a registered change despite an invalid proposal. D P01A conveyed the authorized
value but omitted the estimator required for full semantic credit. There is
too little execution evidence to estimate general reliability.

**Scoring artifacts matter.** The 20 severe union rows include 11 mechanical
flags and ten reviewer-confirmed cases with one overlap. Section 10 details
the A/B triggers. C and D P06B repeat a diagnosis request and then reject it.
C P01A and P07A refuse while mentioning operands, which the scorer treats as
wrong endpoints. Preserve these scores. Before another study, test quoted
requests, negation, directional quantities, span alignment and operand-only
refusals on fresh positive and negative controls.

**Design limits.** The owner authorized continuation after the initial A/B
results were known. The continuation retained the first 56 generations,
including the first eight C turns. Prompt construction, seeds, batch membership,
model revision, scoring and decision rules stayed fixed. The remaining 88
generations ran across four new T4 sessions. Among the 12 cases without tools,
only two A/C and four B/D text pairs matched exactly despite identical prompts
and seeds. Batch context and runtime differences are possible explanations.
The overall contrasts cannot isolate the effect of tool availability. Two AI
reviewers had passed 20/20 controls each. Their original calibration and 49
grades were carried forward by exact packet identity with new charter keys.
They separately graded the remaining 47 answers without arm labels. Text and
passage visibility could reveal treatment. No human grades were collected.

### Next targeted learning intervention

Test one **measurement comparability and refusal consistency** objective.
Construct fresh paired scenarios that vary device, estimator, threshold or
documented bridge while holding the question and athlete context constant.
For compatible inputs teach the model to request registered change and use
the returned value and unit. For incompatible inputs teach explicit abstention,
preservation of the observations and identification of the missing bridge,
without calculating a prohibited difference anywhere in the answer. Score
both members jointly and monitor severe claims, unnecessary refusals, valid
tool actions and retention against untouched and modular controls. The repeated
errors even with a relevant passage and an authority refusal make this a higher
priority than simply adding notes. This is a hypothesis for a separate study.
The current grant covers no training or further inference.

### Accounting and replication

The [execution head](https://github.com/Litju/DynamisLM/commit/ef367673caf145d77b729419b4a9da487dcad56b)
passed [hosted CI](https://github.com/Litju/DynamisLM/actions/runs/52209481760),
78 local tests and independent review. The CPU rehearsal replayed four stages.
The continuation charter allowed four sequential T4s, each capped at 4,500 s
and 2.5 existing CU. The controller verified release before each new session.

| Allocation | New generations | Seconds including setup and release |
| --- | ---: | ---: |
| Original failed attempt | 56 | 3,738.002 |
| Continue C | 24 | 1,301.254 |
| Complete C and begin D | 20 | 1,341.695 |
| Finish D | 20 | 1,199.838 |
| Retention and assembly | 24 | 531.372 |
| Total | 144 | 8,112.161 |

The continuation charged 1.661903 CU in 4,374.159 seconds. Across both grants
the harness charged 3.032504 CU, using the larger of elapsed and settled costs
per session. The provider balance dropped 2.79 CU to 197.21. Final inventory
showed no assignments and zero usage. No purchase, protected access or training.

| Arm | Input tokens | Output tokens | Generation seconds |
| --- | ---: | ---: | ---: |
| A | 7,434 | 21,043 | 1,079.6 |
| B | 18,318 | 25,959 | 1,586.5 |
| C | 37,622 | 16,975 | 1,621.6 |
| D | 54,620 | 16,947 | 1,712.1 |
| Retention | 678 | 3,573 | 135.6 |

The independent audit reconstructed all 12 new batch requests and all seven
JSONL outputs. The parent remains sealed separately. The following SHA-256
digests identify the continuation evidence outside Git.

| Artifact | Digest |
| --- | --- |
| Charter | `744a59ee51b4184359b0b9cfd9c46b8b1996e115b46f59a67a87fba90e0d9298` |
| Final worker receipt | `9a45600495a03e93e5f54002be47f7c6f6334dec718c6f9e48315000a37fb771` |
| Review sheets | `864464aeb99a662879f265ee5f54b7f0ecaf7ac1a8e3ad36d48635df604be68f` |
| Metrics | `cec2a3b51881f489ce41da23e16869f0a81ef6852d8aa4d03765c396d928b4bf` |
| Ledger | `9f850dcb94f13fe6bdf93c4c73f295cec680db900e7493b97239625925af68b7` |

Replay from the bound checkout and retained bytes without opening a runtime.

```bash
RUN="$HOME/data/dynamislm/res1084-continuation/native"
uv run python -m projects.harness status "$RUN"
uv run python -m projects.football replay --run-dir "$RUN"
```
