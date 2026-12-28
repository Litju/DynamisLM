# RES-1084: Shared elite-football development environment and matched native baseline

**Status: `ENGINEERING_READY` (CPU-rehearsed, replayable, 0.0 CU).**
No GPU allocation, model training, protected reserve access, or release is performed or
authorized by this document. The single-allocation Colab T4 baseline inference proposal below
awaits consolidated owner approval.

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
rm -rf /tmp/res1084-cpu-rehearsal
uv run python -m projects.football rehearse --out-dir /tmp/res1084-cpu-rehearsal --test-interruption
uv run python -m projects.football replay --run-dir /tmp/res1084-cpu-rehearsal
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

## 7. Measured single-allocation Colab T4 inference proposal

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
(`151645`, `151643`). It writes each C/D first batch and its admission receipts to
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
