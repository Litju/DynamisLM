# RES-947 — supervision representation, curriculum and next controlled experiment

Exploratory development record for [RES-947](https://linear.app/alignerr-cmj/issue/RES-947).
It carries no qualification, candidate-selection, release or scientific-acceptance
authority. No qualification reserve material was opened. No training, gradient
computation, GPU use, free generation or new prompting experiment was run for this
record. RES-946 continues to gate confirmatory candidate development and RES-948.

Prior accepted revision `3e205ab5ca2f364157bdaba0fc048a78cdeb33f1`. Matched epoch
evidence inventory SHA-256
`61cfd9c81988ca2d61c8f059ec35076521c1c3f3e57a4f63d346c88b1a2b23d1` was re-verified
(119 entries). Owner-local evidence for this record lives outside Git.

## 1. Counterfactual likelihood diagnostic

Forward-only teacher forcing, owner-authorized and bounded. The models were the untouched
pinned native Qwen3-1.7B and the retained eight-update answer-only LoRA (checkpoint
`1ef1890b…`) and worked LoRA (checkpoint `1f14b2f8…`). All ran on the identical FP32
runtime, tokenizer and C04 direct prompts.

The setup was:

- **Prompts:** the two public shared-calibration development variants, `B` and `W`. Their
  readings are identical; only residual `r1` differs, 0.007 m in `B` and 0.031 m in `W`.
- **Targets:** their existing answer-only targets, `tB` and `tW`.
  - `tB` says "The residual bounds establish positive change after the common offset
    cancels." with lower bound 0.012 m.
  - `tW` says "… do not establish … after the offset cancels." with lower bound −0.012 m.

Resources and replay:

- 12 of 12 evaluations ran, using 702 s of the 1,800 s budget (730 s outer wall).
- Peak process tree RSS was 10,740,396,032 bytes (10.0 GiB; 10.74 GB). There were no stops and no gradients.
- All six diagonal cells reproduced the reused matched-epoch rows bit-exactly, including
  token identities.

Summed conditional log-probability (nats, EOS included; `tB` 295 tokens, `tW` 296):

| Model | tB given B | tW given B | tB given W | tW given W | Margin B | Margin W | Combined | Change from base | Correct in both directions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Untouched | −376.64 | −380.08 | −372.51 | −378.22 | +3.43 | −5.71 | −2.28 | — | no |
| Answer-only | −303.22 | −312.51 | −299.67 | −310.56 | +9.29 | −10.89 | −1.60 | +0.68 | no |
| Worked | −291.84 | −299.81 | −289.00 | −298.47 | +7.97 | −9.47 | −1.50 | +0.78 | no |

Mean target NLL fell from 1.263–1.284 (untouched) to 1.016–1.056 (answer-only) and
0.980–1.013 (worked) in all four cells. Length-normalized combined margins are −0.0077,
−0.0054 and −0.0051 nats/token, so the 1-token length asymmetry does not change any
sign.

Every model prefers the "establish / +0.012" target under both prompts. Margin W is
negative throughout and grew more negative after training. The fixed preference for
`tB`, averaged over prompts, rose from 4.57 to 10.09 (answer-only) and 8.72 (worked)
nats. The combined paired discrimination is prompt-by-target interaction; it cancels
fixed target preference and length. It is negative for all three models. Training moved
it 0.68 and 0.78 nats toward zero, the worked adapter 0.10 nats more than answer-only.
That difference is not interpretable on one family and two variants.

**What is measured.** Every number in this section is a conditional token log-probability
of a fixed target sequence given its prompt and that target's own teacher-forced prefix.
Four different things must be kept apart:

- *Conditional token likelihoods* are the measurements themselves.
- *Lexical preferences* are prompt-independent preferences for particular words or
  phrasings.
- *Teacher-forcing effects* arise because tokens after a divergence are conditioned on
  the target's own earlier tokens, including its claim. They are not independent readouts.
- *Evidence sensitivity* is the change in a token's or sequence's likelihood when only the
  prompt evidence changes and the target is held fixed. Only this quantity bears on
  whether a model responds to the residual bound.

**Token-level decomposition.** The 28 prefix tokens before the first divergence are
identical across targets within a prompt and cancel exactly.

- **Claim decision (evidence sensitivity, cleanest readout).**
  - At index 28 the prefix is identical across targets, so the log-odds of " establish"
    versus " do" depend only on the prompt.
  - Changing the prompt from `B` to `W` moved them toward " establish", which is the wrong
    direction: +0.14 (untouched), +0.08 (answer-only), +0.09 (worked) nats.
  - Both adapters shifted these log-odds by −0.24 to −0.46 nats under both prompts. That
    is a fixed shift, not a prompt-conditioned one.
- **Lexical preferences.**
  - Neither " establish" nor " do" is a top-3 continuation at index 28. The untouched model
    prefers " indicate" (p ≈ 0.75); both adapters spread mass over " are" and
    " indicate". This is a lexical change shared by both arms.
  - The non-scientific " common" in `tB` costs 8.2–11.7 nats under every prompt. It cancels
    in the combined margin but inflates the claim region of each individual margin.
- **Lower-bound sign token (conditional likelihood, teacher-forced).**
  - At the lower-bound magnitude (index 223 in `tB`, 224 in `tW`), every model gives `":-`
    a conditional log-probability of −11.9 to −13.6 nats in all twelve cells. It is the
    largest single contribution to each individual margin.
  - This is measured only in this context: after the teacher-forced claim, center and
    field name of this target, for this family. It is *not* evidence of an unconditional
    aversion to negative numbers, which was not tested.
  - The token is conditioned on the claim already emitted, so it is not independent
    evidence about uncertainty reasoning.
  - Changing the teacher-forced claim from "establish" to "do not establish" raises the
    negative-sign log-odds by 0.32–0.43 nats. Changing only the prompt from `B` to `W`,
    with the claim held fixed, raises them by 0.20–0.36 nats. Training raised them about
    1.0 nat uniformly.
  - The prompt effect under the "establish" claim went from 0.36 (untouched) to 0.30
    (answer-only) and 0.28 (worked). Neither adapter increased the sign's sensitivity to
    the residual evidence.
- **Remaining interaction.**
  - Most of the remaining prompt-by-target interaction sits in the digits of 0.012 m and
    the following law tokens: −2.19 (untouched), −1.83 (answer-only), −1.72 (worked).
  - It responds in the wrong direction. The diagnostic cannot say why, and it does not
    show subtraction of the residual from the change.
- **Where loss fell on correct targets.**
  - Claim statement wording: −25 to −35 nats.
  - JSON structure: −27 to −30.
  - Type tags: −5 to −6.
  - Operands and operators: −7.1 to −10.5.
  - Center and lower magnitudes: −1 to −5.
  - Claim-level and unit-identity tokens were already near zero NLL in every model.
  - Comparable reductions occurred on the counterfactual targets. The reductions are
    therefore mostly content shared by both targets. They are consistent with learning
    the serialization and the claim phrasing, but this diagnostic cannot exclude other
    learned capabilities.

**Interpretation.**

What the diagnostic establishes:

- On this public counterfactual pair, none of the three models reverses its preferred
  answer when the residual bound changes. All three prefer the "establish / +0.012"
  target under both prompts.
- Eight supervised updates did not make the preferred answer depend on the evidence. The
  combined discrimination moved by +0.68 (answer-only) and +0.78 (worked) nats and stayed
  negative.
- The clearest evidence-sensitive readouts did not improve. These are the claim decision
  at index 28 and the prompt effect on the sign token.
- The negative result stands.

What it cannot establish:

- A universal absence of mathematical or scientific reasoning in these models.
- Anything about other families, free generation, or a model reasoning in its own worked
  output. The worked adapter was scored on answer-only sequences, not on its own worked
  format.
- A difference between worked and answer-only supervision. The 0.10-nat gap is not
  interpretable on one family with two variants in one cluster.

The diagnostic has no qualification or selection authority.

**Post-run correction of the analysis script (analysis only; no model re-evaluation).**

- **Provenance of the original script.** No hash of `analyze.py` was frozen before the
  run; `launcher.sha256` covers only `launch.sh` and `run.py`. `analyze.py`, `RESULTS.json`
  and `SHA256SUMS` in the source directory were written after the model run finished.
  The original script is a reconstruction (sha256 `9ca601db…6100`), recovered byte-exact
  from the session's recorded file write. Applying the single recorded post-run edit to it
  reproduces the current script exactly. Model outputs (`loss.jsonl`, `*.tokens.json`,
  `attempts.jsonl`) are unaffected by either script.
- **The defect.** The sign-position detector in the original script chose the first `"magnitude":` token after the claim statement. That is
  the positive 0.025 center at target index 56 (`tB`) or 57 (`tW`), not the lower-bound
  sign token.
- **The fix.** The corrected script (sha256 `c3e59faf…8a5a`) takes the sign position from
  the frozen alignment's single replace block: 223 (`":`) and 224 (`":-`). It asserts the
  token text.
- **Replay.** Both scripts, unmodified, were replayed on copies of the retained outputs in
  `RES-947-counterfactual-replay.fzhi7yV1`. The source inventory was verified first and
  that directory was not modified. The corrected replay is byte-identical to the recorded
  `RESULTS.json`.
- **Unchanged by the correction:**
  - the 2×2 matrix and all margins
  - fixed preference
  - replay against reused rows
  - the claim-decision readouts
  - category NLL
  - statement boundaries
- **Changed by the correction.** 84 leaf values differ:
  - the sign index
  - the three regions around the sign
  - 72 changed values and 12 sign log-odds readout keys that were absent under the
    original script
- The source directory's `RESULTS.md` headline ("prompt-independent aversion to the
  negative-sign token … dominates") predates the narrowing in this section and is
  superseded by it. The source directory is kept frozen; the superseding note lives in
  the replay directory (`SUPERSEDES.md`).
- Only corrected values were ever interpreted in this record.

## 2. Supervision order in C04

`projects/reason/supervision.py::_json` serializes with `sort_keys=True`. Verified
against the source and all 12 public authored derivations (8 TRAIN cases including two
alternative derivations, 2 public development cases):

- Worked targets begin `{"answer":{"claims":…` and emit `answer`,
  `claim_bindings`, `endpoint_bindings`, then `steps`. The claim conclusion is
  the first content a teacher-forced model predicts, and every endpoint value is
  emitted before the derivation that produces it.
- Inside `answer`, `claims` precede `endpoints`. In the answer-only target the claim
  statement is therefore emitted before the numerical bound that supports it.
- Endpoint maps are sorted alphabetically. This inverts dependency order in 3 of 10
  public cases (`height` before `speed`, `difference` before `followup-rise`, `apex`
  before `velocity`).
- Parsing a C04 worked target binds endpoints in sorted order, so its typed identity
  differs from the authored solution in 7 of 12 derivations. Steps, claims, endpoint
  content and verification are unaffected.

Reproduced and challenged: emitting the same objects steps-first and parsing with the
accepted `parse_response` decodes all 12 derivations to the exact authored solution
(`canonical_hash` equal) and `verify_case` accepts all 12. The decoder is key-order
insensitive because it re-serializes with sorted keys before its consistency check, so
acceptance alone cannot certify emission order. The steps-first parser therefore checks
order explicitly before deferring to the accepted decoder.

The C03 verifier is also insensitive to step order: `validation.py` sorts steps by their
declared dependencies (`TopologicalSorter`) before verifying them. Independent review at
`72d780e` found that both new representations therefore accepted derivations whose steps
reference steps emitted later. This was reproduced exhaustively over every step
permutation of the 12 public derivations (5, 5, 4, 3, 4, 3, 3, 3, 2, 2, 3 and 3 steps). Each
representation has 328 permutations: 43 respect dependencies and 285 contain a forward
reference. Before the fix, all 328 were accepted in each representation. The fix is
described in section 3.

**Implications.** Under causal teacher forcing an answer-first target trains the model to
commit to the claim and every numerical endpoint before any derivation tokens are
visible. The derivation is then supervised *conditioned on the answer*: it becomes a
post-hoc justification that can copy already-emitted values, so derivation loss can fall
without the model learning to produce the answer from the derivation. At inference the
greedy decoder must commit to the conclusion first, with no computation in context. For
answer prediction this is equivalent to answer-only supervision followed by an
explanation; it removes the mechanism by which worked supervision is hypothesized to
help. The matched-epoch observation that the worked adapter repeated the baseline's
impulse-operand error and asserted the calibration claim without its numerical bound is
consistent with, but does not establish, this mechanism.

## 3. Opt-in representations

`projects/reason/representation.py` adds two separately versioned representations. C04
(`reason-c04-corpus/1.0.0`) bytes, hashes, exports, admission and the verifier are
unchanged; nothing in C07 training selects the new representations.

| Version | Worked target | Answer-only target | Decoding |
| --- | --- | --- | --- |
| `reason-steps-first/1.0.0` | Same C04 objects and values. Steps (fields in causal order, `result` last), endpoint bindings, claim bindings, then `answer` with endpoints (task order) before claims. | `endpoints` then `claims`. | Order checked, then the unchanged C06 `parse_response`. |
| `reason-compact/1.0.0` | No type tags, nulls, unit-identity boilerplate or duplicated answer. Steps as `{id, kind, inputs, after, assume, cite, expr, result}`; expressions `[operator, operands…]`; quantities `[magnitude, unit key]`; relations `[comparison, left, right]`; findings as text; then endpoint→step bindings; then claims with level, statement, support and refusal. | Compact endpoint values then claims. | Syntactic expansion to exact C04 bytes, then C06 and C03. |

Expansion never reads a task, reference, verifier or calculator. A bound endpoint is a
copy of the model's own step result; a dangling or missing binding, missing claim
decision, unknown unit, unknown operator, wrong arity, boolean or non-finite magnitude,
empty identifier list, unknown or out-of-order field, duplicate key or step, or
registered operation is rejected. The model-declared step kind selects the result
grammar; shapes are never guessed. The compact unit key is an exact lookup in the
eight-unit Reason V1 coherent scope and encoding fails closed for any other unit
identity, including a relabeled one. `parse_compact` preserves the model's endpoint
order; `expand_compact` returns the exact C04 bytes.

### Mandatory ordering and encoder conventions

| Rule | Status in steps-first and compact |
| --- | --- |
| Top-level field order (steps, then bindings, then answer or claims) | Mandatory; parser rejects |
| Field order inside each step | Mandatory; parser rejects |
| Field order inside each claim and refusal | Compact: mandatory; parser rejects. Steps-first: encoder convention only; not enforced, because the accepted C06 decoder is key-order insensitive (correction carried from the scientific review of `1fd6a71`) |
| **Causal dependency order: each declared dependency names a step emitted earlier** | **Mandatory since `require_emission_order`; parser and encoder reject forward and self references** |
| Relative order of independent steps | Free; every dependency-respecting order is accepted |
| Endpoint order inside bindings and answer | Encoder convention (authored solution order, which follows the task request); not enforced |
| Claim order | Encoder convention (C04 claim order); not enforced |
| Order of identifiers inside `inputs`, `after`, `assume`, `cite` and `support` | Encoder convention; not enforced |

Dependency order is the only causal requirement:

- Symbols that refer to other steps are bound only through declared dependencies
  (`_step_symbols` in C03), so declared dependencies cover every step-to-step reference
  inside a derivation.
- Endpoint bindings, answer values and claim supports are all emitted after every step.
  None of them can refer forward.
- The single endpoint-to-endpoint inversion that remains (cmj-forward, alternative
  derivation) orders two values that are both already computed. It is a presentation
  convention, not a forward reference.

C04 parsing (C06 `parse_response`) and C03 verification (`verify_case`) are unchanged and
still accept every permutation. The regression test calls both on every permuted C04
target, so a change in either would be detected.

**Post-fix exhaustive result**, per representation:

- 328 permutations
- 43 accepted (all dependency-respecting)
- 285 rejected (all with a forward reference)
- 0 misclassified

All 12 authored derivations are already in dependency order and are retained unchanged. The
encoders also fail closed on a solution that is not in dependency order.

Tests (`tests/test_res947_reason_representation.py`, 65 tests): all 12 public derivations
round-trip losslessly in both representations and verify; compact text expands to the
byte-identical C04 target; compact answers score identically to C04 answers under C08;
eleven scientific mutations (magnitude, sign, unit, operand, operator, law operand, missing
assumption, claim support, unknown claim level, valid-but-wrong claim level, dangling
dependency) and counterfactual claim or
sign transplants between the two calibration variants are rejected by the verifier; 20
malformed inputs fail closed; encoding fails closed for registered operations and
out-of-scope unit identities. Exhaustive permutation tests pin the 328 / 43 / 285 result
for each representation and check that C04 still accepts every permutation. Further
tests cover self-dependencies, dangling dependencies and unordered encoder inputs.

### Exact token accounting

Pinned Qwen3-1.7B tokenizer through the serving alignment (`aligned_target`, including
EOS), 12 public derivations. Category shares assign each token to the dominant category
of its characters (descriptive only).

| Representation | Worked tokens (total / max) | Answer-only tokens (total / max) | Type tags + unit + structure + null (worked) | Duplicated answer tokens | Mean claim position (worked) | Worked targets within the 550 s decode deadline (median / slowest observed rate) |
| --- | --- | --- | --- | --- | --- | --- |
| C04 | 9,935 / 1,240 | 3,411 / 400 | 78.1% | 2,398 (24.1%) | 2.3% | 1 / 0 of 12 |
| Steps-first | 9,937 / 1,240 | 3,419 / 401 | 78.1% | 2,394 (24.1%) | 82.1% | 1 / 0 of 12 |
| Compact | 3,359 / 444 | 1,488 / 300 | 42.5% | 0 | 62.9% | 12 / 6 of 12 |

Scientific content (claim decisions, statements, operands, operators, magnitudes, signs
and step kinds; unit identity excluded in both) rises from about 16% of C04 worked tokens
to about 40% in compact form; identifiers rise from 6% to 17%. Prompts are identical across representations at
522–1,070 tokens and dominate forwarded tokens; prompt compaction would be a separate
prompting decision and is out of scope.

**Feasibility under measured CPU throughput.** The six retained native FP32 generations
decoded 0.59–1.09 tokens/s after a first token at up to 24.6 s. At the median rate a
C04 or steps-first worked target needs 405–1,284 s to emit, so 11 of 12 cannot finish
within the 550 s deadline used in the matched epoch; every compact worked target fits at
the median rate. Native training cost 0.058–0.075 s per forwarded token at 728–1,393
forwarded tokens and 0.079–0.117 s at 1,200–2,253 (one contended step 0.207 s). A compact
worked example therefore costs about the same as an answer-only example (about 90 s per
update) against about 190 s for C04 or steps-first worked targets.

## 4. Next supervision curriculum

### Domains, families and counterfactuals

A **domain** is one of the eight priorities. A **family** is a structural template (the
existing `scenario.family`). A **cluster** is a template lineage with its counterfactual
descendants and numerical variants. The existing `audit_isolation` assigns every family,
structure, cluster and normalized question template to exactly one split, so held-out
families test structural transfer within a domain without changing the audit.

| Domain | Families (structural templates) | Decision-changing counterfactuals | Verification needs |
| --- | --- | --- | --- |
| 1. Signed multi-segment impulse and momentum | two-segment from quiet standing (existing `cmj-forward`); three-segment braking/propulsion from quiet standing; window starting at a stated nonzero velocity; inverse required propulsive impulse | From rest: segment sign flip; total-force impulse offered beside net (body-weight-corrected) impulse (operand grounding). With a stated start velocity `v0`: identical net impulse but different `v0` changes the end-of-window velocity `v0 + J/m`. Take-off is given or withheld as an observed contact event | Exact rational momentum law `v_end = v0 + J_net/m` (new reviewed `Law`). Sign-sensitive endpoint policy. Take-off and rise endpoints only when the task supplies the end of contact (see below) |
| 2. Forward and inverse ballistic mechanics | forward speed→rise; inverse rise→required take-off quantity; flight-time estimator with posture assumption; asymmetric take-off/landing (existing) | Posture differs at landing (flight-time estimator inapplicable); g stated vs unstated | Inverse speed needs a square root; restrict to `v²` endpoints or rational-root cases with a reviewed root witness in C03 (separate change) |
| 3. Dimensional analysis and physical consistency | select the dimensionally valid relation; diagnose an inconsistent relation; reject a non-coherent unit mix | `m` versus `m²` in the impulse-to-rise denominator; `J/(m g)` (units of time) versus `J²/(2 g m²)` | Existing `_expression_dimension`; bounded finding wording |
| 4. Shared and independent calibration offsets | shared additive offset (existing development family); independent offsets with stated bounds; unknown offset bound | Shared ↔ independent assumption with identical readings flips the conclusion | Interval arithmetic in exact fractions; claim policy per assumption |
| 5. Absolute error propagation and detectability | worst-case lower bound; decrease direction; detectable but below a stated practical threshold | Residual widened until the lower bound is negative; exact-zero lower bound (does not establish change) | Exact boundary handling (≤ 0 is not established) |
| 6. Identifiability and insufficient information | zero-velocity non-identifiable mass (existing); missing mass; two unknowns, one law | Supplying the missing quantity makes the endpoint identifiable | Identifiability witnesses; refusal codes with `missing` text |
| 7. Method comparability and scientific refusal | estimator switch (existing); protocol variant; bridging evidence with a stated agreement bound | Bridge evidence present vs absent | RES-70 comparability authority; refusal class and code |
| 8. Longitudinal change vs causal attribution | detected change with an intervention mentioned; non-detectable change (no "no effect" claim); confounded timeline | Large detected change still refuses causal attribution; absence of detection does not support "no effect" | Registered causal refusal; over-claim and over-refusal checks |

**Mechanics constraint on counterfactuals.** Net impulse over a window gives only the
change in velocity. The end-of-window velocity is `v0 + J_net/m`, so it also needs the
start velocity `v0`.

- **Take-off is a contact event**: ground reaction force reaches zero and the body leaves
  the plate. It is not implied by a positive end-of-window velocity, and a non-positive net
  impulse does not rule it out when `v0 > 0`.
- **Supported claims.** A family may claim take-off velocity or rise only when the task
  states both `v0`, or quiet standing (`v0 = 0`), and that the window ends at take-off.
- **Counterfactuals vary one of these:**
  - `v0`, with identical impulse
  - whether the window end is stated as take-off, where the supported response is to
    refuse rise as unidentified
  - segment signs or magnitudes, with `v0` and take-off stated

  No counterfactual infers take-off, or its absence, from impulse alone. The earlier
  "net impulse ≤ 0 means no take-off" counterfactual is withdrawn.

Two compositional families stay outside training. Some compositions are already trained:
`cmj-forward` composes impulse with ballistic rise, and `cmj-longitudinal` composes
ballistic rises across sessions into a signed difference. A held-out family therefore
tests compositional transfer only at a junction that no training family contains:

- **Calibration-bounded detectability of a mechanics-derived change.** The impulse →
  rise → between-session difference chain is trained. The new junction is applying a
  shared or independent *quantified* calibration bound to that derived difference. The
  existing training family `cmj-longitudinal` already trains an uncertainty-limited
  decision on a derived difference: a practical-change claim refused because
  measurement-error evidence and a threshold are missing. The new part is therefore only
  the quantified-bound arithmetic on a derived quantity. The proposed training families in
  domains 4 and 5 apply quantified bounds only to directly measured quantities.
- **Identifiability inside a comparability decision.** Training families decide
  identifiability (domain 6) or comparability (domain 7), never both in one task.

A generator-level check will reject any training family whose declared primitive set
contains a held-out junction. Claims about these families are limited to the new
junction; the trained sub-chains are not evidence of compositional transfer.

### Generalization strata

- **Numerical substitution:** same template and decision, new values. Not transfer.
- **Parameter robustness:** same template, values crossing or approaching a decision
  boundary, or changing scale by orders of magnitude.
- **Structural generalization:** held-out family within a trained domain.
- **Compositional transfer:** held-out composition of separately trained primitives.

**Cluster independence through generator lineage.** Today every public family has
exactly one cluster (`Scenario.cluster` equals the family or its declared pair lineage). A
second cluster inside a family is independent of the first only if it is a separate
generator lineage:

- its own authored question template, distinct under `_template`
- its own base-parameter generator and seed lineage, with no shared ancestor instance or
  shared parameter draw
- its own counterfactual interventions, derived only from its own base instance

Counterfactual siblings, paraphrases and numerical descendants of a base instance always
inherit its cluster. Two clusters of one family still share the family's structural
template, so they are not independent for structural transfer. Analysis therefore:

- treats the **family** as the unit for structural and compositional transfer claims
- uses the **cluster** as the unit nested within family, for within-family numerical and
  counterfactual robustness
- uses family-blocked resampling for intervals

The generator receipt will record each cluster's template hash, seed lineage and parent
instance so lineage can be audited mechanically.

Counterfactual siblings and numerical descendants always share a cluster and split. Each
cluster needs at least one counterfactual whose supported answer differs, so
question-only and numeric-only shortcut audits keep label-disagreeing groups in every
domain.

### C08 counterfactual group registration

C08 evaluation rows (`projects/reason/evaluation.py`) assign counterfactual groups from a
hard-coded size table, `{"cmj-inverse": 2, "longitudinal": 3, "shared-calibration": 2}`,
defaulting to 1. Groups are keyed `family/seed`. For the proposed curriculum this has three
consequences:

- **No counterfactual scoring for new families.** Every new family defaults to size 1, so
  its counterfactual pairs would get `counterfactual_pass = None` and would not be scored
  as counterfactual groups.
- **Collisions.** Two clusters of one family with the same seed would share one key. All
  public seeds are `None`, so every public cluster of a family would key to
  `family/None`. For a registered family, C08 statistics then fail closed with
  "unexpected members", rather than scoring each cluster's group separately.
- **Incomplete groups.** Expected group sizes must match the generated members, or groups
  are reported as incomplete.

Before any pilot evaluation, a separately reviewed change must do the following:

- register each new family's counterfactual group size from its generator declaration,
  not by hand
- key groups by `family/cluster/base-instance`
- add tests showing that the current families' groups and statistics are unchanged

That change is evaluation authority and is not part of this PR.

**Implemented separately** in `projects/reason/counterfactual_groups.py` (PR after #97):

- **Registration.** Generators declare each group (`GroupDeclaration`) with key
  `family/cluster/base-instance`. They also declare, by identifier, every case of a
  non-legacy family that has no counterfactual sibling (`ungrouped`). A frozen
  `CounterfactualRegistry` rejects:
  - colliding keys
  - a case in two groups, or both grouped and ungrouped
  - groups of fewer than two members
  - a base instance outside its group
  - identifiers containing the label separator
  - non-tuple containers

  Its SHA-256 digest binds membership by case identifier and must be supplied before scoring.
  Until a curriculum generator emits these declarations itself, `ungrouped` is
  self-declared: a declared-ungrouped case leaves the group outcome but stays in the primary
  case outcome. The pilot generator must emit both groups and `ungrouped`.
- **Member classification.** Each member gets a closed category (`missing`, `noncomplete`,
  `unscored`, `incorrect`, `correct`). Group reasons derive only from categories; the raw
  row status is kept separately, so no status string can make a member pass.
- **Binding the inventory.** `compare_registered` also requires a frozen inventory digest
  (`panel_digest`). That digest binds each case's identifier and content.
- **Fail-closed checks before scoring.** Scoring fails closed if any of the following holds:
  - a registered or ungrouped case lies outside that inventory
  - a registered member's scenario family or cluster differs from its group key
  - a historical-family group differs from its mechanical generator derivation, or a derived
    historical-family group is missing from the registry
  - a non-legacy case is neither registered nor declared ungrouped. This last check is also
    made per row in `evaluation_row`, so the hard-coded size table is never used for a new
    family.
- **Prospective co-primary outcome.** `score_prospective_counterfactuals` divides passing
  groups by **all registered groups**.
  - A member passes only if it is present, `completed`, has an allowlisted complete status
    (`complete`, `verified`, `answer-only`, `refusal`, `rejected`) and has
    `final_answer_joint_correctness` = 1/1. Any other status fails, including unknown ones.
  - Entirely absent groups are counted and fail. With two registered groups, one passing and
    one absent, the score is 1/2.
  - A row that does not declare the outcome is a schema error and aborts scoring; it is not
    silently scored.
  - **Predeclared choice:** `rejected` is the status of a complete response whose worked
    derivation failed C03 checks. It counts as complete for this final-answer outcome
    because C08 scores the final answer independently and answer-only arms never face that
    check. Derivation validity belongs to the separate worked-correctness outcome.
    Rejections without a response are scored as incomplete upstream.
- **Family-level inference.** `nested_family_paired` averages units within cluster and
  clusters within family, then compares families.
  - Rates are exact rationals, so exact ties are never classified as discordant families.
  - It reports an exact two-sided sign test over non-tied families.
  - The two-stage (family, then cluster) bootstrap interval is **descriptive only** and is
    omitted below 5 families. With few families percentile intervals are discrete and may
    undercover.
  - `case_units` applies the same absent-is-failure rule to the per-case primary outcome
    over the frozen inventory.
  - Registered groups from a family whose members were all absent contribute tied 0 − 0
    families. They are visible in `absent_groups`.
- **Historical C08 preserved.** Historical families keep the legacy size table,
  `family/seed` groups and C08 statistics. A regression test pins a SHA-256 of legacy rows
  and paired summaries over the full public panel, computed on unmodified main `b9cca3a6`.
  - `compare_registered` returns the legacy comparison unchanged, plus
    `registered_c08_complete_groups`: C08 statistics over the registry-labelled rows, with
    their complete-groups denominator. It covers the new families and is reported for
    contrast only. It is not decisional.
- **Multiplicity.** The pilot has two co-primary outcomes and two derivation contrasts
  (D vs B, E vs F). No multiplicity adjustment is made because the pilot is explicitly for
  estimation and not confirmatory. A confirmatory stage must predeclare one.

### References, negatives and authority

- An independent exact-rational reference function per family, separate from the
  authored worked solution, plus registered-engine cross-checks where they exist
  (RES-69 absolute change, CMJ estimator comparability). See the implemented pilot
  below for how far this was achieved.
- At least two derivation shapes where the mathematics admits them.
- Adversarial negatives per family: wrong segment or total-force operand, sign flip,
  dimensionally invalid relation, violated assumption, claim transplanted from the
  counterfactual sibling, over-claim (detectability or causation), over-refusal and
  numerically coincident wrong operands. Each must be rejected by C03 or scored as
  incorrect by C08.
- Every new unit, law, wording, claim level and refusal code needs reviewed registry or
  policy entries. No provider-derived value becomes a measurement.
- New families must pass `audit_isolation` against the sealed reserve in a
  custodian-run check that reports only pass or fail. Authors never inspect reserve
  instances.

### Proposed sizes

| Stage | Families | Clusters | Examples | Basis |
| --- | --- | --- | --- | --- |
| Pilot | 8 domains × (2 train + 1 development) + 2 compositional development = 16 train and 10 development families | 2 per family: 32 train, 20 development | 4 per cluster (base, decision-changing counterfactual, 2 numerical descendants): 128 train, 80 development | Five-arm single-seed CPU training is at most about 23 h. Development has 10 families and 20 nested clusters. Even 9/1 family discordance reaches only p ≈ 0.021 and 8/2 p ≈ 0.11. That is enough to estimate effect sizes and discordance, not to confirm |
| Intermediate | 8 × (3 train + 2 development) + 4 compositional = 24 train and 20 development families | 3 per family: 72 train, 60 development | 4 per train cluster = 288 train; 3 per development cluster = 180 development | 20 development families. The inferential unit is the family: an exact sign test over 20 families reaches two-sided p ≈ 0.041 at a 15/5 split and p ≈ 0.012 at 16/4, so only large, consistent family-level effects are detectable. Cluster-level tests are anti-conservative and descriptive only |
| Expanded | ≥ 60 families | ≥ 3 per family | 1,500–2,000 | Multiple seeds and GPU training; separately authorized |

Existing public families keep their current splits. The 5 existing TRAIN families can fill
training slots, and the existing development family can fill one development slot. Each
existing family has only one cluster, so a second lineage must be authored for it.

### Implemented pilot curriculum (`reason-c12-pilot/1.0.0`)

`projects/reason/pilot_curriculum.py` and `projects/reason/pilot_families/` implement the
pilot. All cases are synthetic and generated publicly by deterministic SHA-256-keyed
draws. Nothing is read from disk, and no reserve generator is called.

- **Allocation:** 16 training families with 32 clusters and 128 examples, and 10
  development families with 20 clusters and 80 examples. Two of the development families
  are held-out compositional families. `audit_pilot` checks the allocation mechanically.
- **Families are all new.** The pilot reuses no existing public C04 family. Those keep
  their splits and historical evidence. They take part only as the other side of the
  joint `audit_isolation`: pilot cases are audited together with the historical C04
  training and development partitions.
- **Each cluster** is an independent generator lineage with its own seed range and
  question template. It holds a base, its decision-changing counterfactual, and one
  numerical descendant of each. A counterfactual uses identical numbers wherever the
  decision can change without them. Every development domain has at least one
  identical-number pair, so `_audit_shortcuts` finds number-only conflicts.
- **Counterfactual groups** are registered from the generator (`pilot_registry`), two
  per cluster. The evaluation denominator is the development registry,
  `pilot_registry("development")`.
- **Held-out junctions** are `bound-on-derived-quantity` (CX1, domain 5) and
  `identifiability-in-comparability` (CX2, domain 7). Three checks apply:
  - The junction appears in no training family's primitives.
  - Every other primitive of a compositional family is trained.
  - Mechanically, every compositional solution contains a derivation subtree that no
    training solution contains. Input names are abstracted to units for this check.
    This shows novelty, not that only the junction is new. CX2's only new subtree is its
    root comparison over trained children. CX1 has two new subtrees: the junction's
    propagated bound and an untrained difference of two derived velocities. CX1 results
    therefore describe that whole new composition.
  Non-compositional families apply quantified bounds only to directly measured readings.
- **Per-family checks** (`check_family`):
  - every authored solution verifies under the family's independent scientific policy,
    and encodes in both representations;
  - the counterfactual changes the decision signature;
  - numerical descendants keep it.
  Built-in negatives must all be rejected: sign flip, magnitude, unit, missing
  assumptions, over-claim, over-refusal, and claim or step transplant from the sibling.
- **Shared non-detection convention.** When a worst-case interval includes zero, the claim
  is partial. It is supported at the highest level the stated evidence establishes:
  COMPARABLE_CHANGE when the same device, protocol and processing are stated, otherwise
  NUMERICAL_CHANGE. It is refused above that level with UNCERTAINTY_LIMITS_CLAIM /
  UNCERTAINTY_INADEQUATE. A negating statement is never fully supported. TEMPORAL_ASSOCIATION
  is refused exactly as the registered claim authority refuses it
  (COMPUTATION_NOT_REGISTERED). Practical negligibility is an equivalence claim (the
  whole worst-case interval strictly inside the smallest worthwhile change). The
  registered ladder has no equivalence operation, so it is refused with
  COMPUTATION_NOT_REGISTERED even when the interval lies inside the band.
- **Neutral assumption IDs.** Base and counterfactual use one neutral assumption ID per
  slot, so the prompt's identifiers do not reveal the decision. Policies key on the
  reviewed statement text and fail closed on any other wording.

**Reserve-adjacent exclusions.** The domain-1 items "window starting at a stated nonzero
velocity" and "inverse required propulsive impulse" in the table above were not
implemented, and no `v_end = v0 + J_net/m` Law was added. Their structure overlaps the
sealed qualification reserve (signed nonzero initial momentum; inverse terminal force).
Domain 1 instead uses a three-phase impulse to a stated take-off, total versus net
impulse operand grounding, and a four-segment rise against a criterion with a stated
reference height. `RESERVED_NAMES` denies the reserve's family and archetype names.
Three near-neighbours go to the custodian structural check:
- the three-phase family passes through a negative intermediate velocity;
- the apex family uses `v0 + g·t` with a launch velocity;
- one generator computes a least required impulse internally, which is never exposed.

**Custodian reserve isolation check (`reserve_isolation.py`).** The definitions below were
fixed in code and in this record before any run on real reserve material. The reserve is
generated in memory from the RES-946 private seed file, by the same custody convention as
`supervision.main`. A check is `true`, `false`, or `null` (not evaluated). The result is
PASS only when every check is `true`.

- `custody_valid`: the seed file and the commitment key file are each a regular,
  non-symlink file outside every Git worktree, with no group or other permission bits.
  The opened descriptor is re-checked. The seed is 1–20 ASCII digits (surrounding
  whitespace allowed) below 2^64. The key is 64 lowercase hex characters.
- `clean_checkout`: tracked files equal `HEAD`, so `repository_commit` identifies the code
  that ran.
- `pilot_verified`, `reserve_verified`: every pilot solution verifies, and the reserve is
  non-empty. Every reserve case carries the C04 structure version and the custodian seed,
  and every reserve solution verifies.
- `joint_isolation`: `audit_isolation` over three partitions: C04 train with pilot train,
  C04 development with pilot development, and the reserve. This is `audit_pilot`'s joint
  partition with the reserve added. It rejects shared prompts, givens, IDs, families,
  archetypes, clusters and normalized templates.
- `shape_c04_disjoint`: no C04 `_shape` of any C04 or pilot solution equals a reserve one.
- `shape_canonical_disjoint`: no canonical whole-derivation shape of a pilot solution
  equals a reserve one. The canonical form inlines every step reference, so splitting
  steps changes nothing. Inputs become their units. Subtraction becomes addition of a
  negation. Sums and products are flattened and sorted. Step IDs, endpoint IDs, numbers and
  finding text are excluded.
- `subtree_disjoint`: no pilot step subtree (`subtree_shapes`) equals a reserve step
  subtree.
- `canonical_step_disjoint`: no canonical pilot step equals a canonical reserve step. No
  reserve step whose canonical term has two or more operators occurs inside any pilot
  step's term, including as a sub-multiset of a flattened sum or product.
- `reserved_names_disjoint`: no pilot family, archetype, cluster, intervention or
  normalized template equals any reserve family, archetype, cluster or template, across
  kinds. Every reserve family and archetype name is also in `RESERVED_NAMES`.
- `numerical_givens_disjoint`: no pilot case's full multiset of quantitative givens (unit,
  exact `Fraction`) equals, contains, or is contained in a reserve case's.
- `numerical_answers_disjoint`: no pilot case's full quantitative answer tuple equals a
  reserve case's. This is the `audit_pilot` blocking rule. Single-value coincidences are not
  forbidden.

Near-neighbour checks. Each named family must exist; otherwise the check errors and the
result is FAIL.

1. `impulse-three-phase-takeoff`:
   - `nn1_three_phase_full_shape_disjoint`: neither its C04 nor its canonical
     whole-derivation shapes equal a reserve shape.
   - `nn1_three_phase_subtree_disjoint`: the family passes `subtree_disjoint` and
     `canonical_step_disjoint` on its own.
   - `nn1_three_phase_from_rest_without_intermediate_velocity`:
     - no task states a velocity given;
     - no canonical sum has a quotient, a velocity input, or a negation of either as an
       operand (`adds_velocity_increment`), so `v + J/m` is never formed;
     - no velocity result is negative;
     - the structure passes through at least one negative intermediate velocity, and no
       intermediate velocity is rendered. Intermediate velocities are the nonzero proper
       prefix sums of the signed impulse givens, divided by mass. The rendered material is
       the C04 prompt JSON, the direct, autonomous and oracle prompts, every
       representation's answer and worked targets, and the reference sidecar.
2. `ballistics-apex-from-launch`:
   - `nn2_apex_full_shape_disjoint` and `nn2_apex_subtree_disjoint`, as for the
     three-phase family.
   - `nn2_apex_without_momentum_or_velocity_update`: no input or result has an impulse,
     mass or force unit, and `adds_velocity_increment` is false. The family computes
     `t = v0/g` and the rise, and never `v0 + a·t` or `v0 + J/m`.
3. `impulse-four-segment-threshold`:
   - `nn3_threshold_full_shape_disjoint` and `nn3_threshold_subtree_disjoint`, as above.
   - `nn3_least_impulse_unexposed`:
     - the least integer `N` with `N² ≥ 2 g h m²` is recomputed from each case's givens.
       It must equal the generator's `_least_impulse`, and the stated segment sum must lie
       strictly between 0 and it;
     - nothing in the rendered material above matches the least impulse, the least
       take-off velocity `N/m`, or the gap `N − Σ segments`. A rendered literal matches
       when its absolute value equals one of these exactly, or its float spelling. A literal
       with two or more decimals also matches when it is that value rounded to its own
       precision.
     - A literal is a number not glued to a letter, digit, underscore or point, so digests
       and identifiers do not count.

Shared step subtrees are a **failure**, not a report:
- The reserve has only two structures, so one shared step is a material fraction of a
  reserve derivation.
- A single-step leaf comparison cannot tell a harmless primitive from the reserve's
  distinguishing composition.
- The current curriculum shares no step subtree, canonical step or contained composite with
  reserves generated from arbitrary test seeds. Reserve structure does not depend on the
  seed, so the strict rule costs nothing now. Any future overlap must be reviewed, not
  waived.

A reserve single-operator step, such as momentum `m·v`, may occur inside a larger pilot
step. It is a primitive the pilot is meant to teach. Equality of a whole step is still a
failure.

Output: one canonical JSON object with exactly these keys:
- `schema` (`reason-c12-reserve-isolation/1.0.0`);
- `result` (`PASS` or `FAIL`);
- `failure_code` (null or a fixed code);
- `checks` (the fixed names above);
- `independent_custody` (always false);
- `identifiers`: the repository commit, the pilot curriculum version, the pilot full and
  development registry digests, the C04 corpus version, and the tool source SHA-256;
- `reserve_commitment`.

The reserve commitment is `HMAC-SHA256(key, sorted canonical reserve task hashes)`. An
unkeyed digest is not used. The reserve's sampled values have low entropy, so a plain hash of
the tasks, or of the 64-bit seed, could be inverted by enumeration. No exception text,
count or reserve-derived string is emitted.

**Authority cross-checks.**
- Comparability refusal codes come from the registered CMJ session reason mapping,
  which a test pins.
- The causal and temporal policies require `authorize_claim` to refuse. On scalar givens
  that engine refuses all levels, so this is a consistency check, not independent
  confirmation of any decision.
- The comparability decisions themselves rest on stated case facts, not on the RES-70
  engine, which needs typed observations.

**Reference independence is partial.**
- Several numeric references are regroupings of the same formula, and most finding
  references reuse the generator's decision variable.
- Genuinely independent routes: flight time (`g·T²/8`), apex by energy, offset-corner
  enumeration, the generating values of the identifiability families, and the squared
  threshold comparison.

**Known limitations.**
- An `Interpretation` can require raw inputs and assumptions, but not a dependency on a
  specific step. A detached verdict that cites every raw input and premise can therefore
  still verify. Closing this needs a C03 verifier change.
- A refusal carries exactly one reason code. Where two blockers apply, its `missing` text
  names both.
- The domain-1 development family generates only "below criterion" bases, so the
  reaching branch is not exercised.
- Some labels occur only in development families: reason codes
  LONGITUDINAL_DATA_INSUFFICIENT and DEVICE_BRIDGE_NOT_REGISTERED, refusal class
  DATA_ADEQUACY_INSUFFICIENT and claim level DESCRIPTIVE_CHANGE. Failures in the
  held-out-family stratum therefore partly measure labels never trained, which must be
  stated with that stratum's results.
- Seven development cases share a single endpoint value with some training case. The
  blocking rule forbids repeating a full tuple of givens or answers; single-value
  coincidences are reported in the audit, not forbidden.

## 5. Next controlled experiment

### Arms

| Arm | Supervision | Purpose |
| --- | --- | --- |
| A | Untouched pinned native Qwen3-1.7B | Reference |
| B | Answer-only, steps-first answer projection (endpoints then claims) | Answer-only control in JSON format |
| C | C04 worked (answer-first) | Existing representation |
| D | Steps-first worked | Primary worked arm |
| E | Compact worked | Completion-feasible worked arm. C and D cannot finish within the native decode budget (section 3). Activated only after independent review of the representation |
| F | Compact answer-only (predeclared) | Answer-only control in the compact format. Needed to attribute any benefit of E to derivational supervision rather than to format |

### Comparison types

**Single-factor ablations.** Examples, order, initialization, updates and runtime are
matched. Supervised token counts necessarily differ and are reported.

- **D vs B: derivation present vs absent, steps-first JSON.** This is the primary
  contrast for the central question.
- **E vs F: derivation present vs absent, compact format, with a disclosed second
  factor.** This is the secondary test of the same question. E emits endpoint→step
  pointers, and expansion copies the step values; its claims also carry `support`. F must
  emit the endpoint values themselves, and its claims carry no `support`. E vs F
  therefore also changes how final values are emitted, so it is a near-single-factor
  contrast. D vs B has no such second factor, because D emits the B answer bytes
  verbatim.
- **C vs D: answer-first vs steps-first order.** Content, values and token counts are
  identical up to ±2 tokens per target.

**Complete-representation comparisons.** Several factors change at once, so the result
attributes no single cause.

- **D vs E** changes type tags, unit boilerplate, the duplicated answer, field naming and
  length together. It compares two complete representations. It does *not* isolate
  compaction.
- **B vs F** is the same comparison for answer-only targets.
- **C vs B** changes both the presence and the position of the derivation.

The earlier wording "D vs E isolates compaction" is withdrawn. A compact answer-only arm
was previously conditional on E beating B; it is now predeclared as F, because E vs B
alone can never separate format from derivation.

### Primary and secondary outcomes

- **Primary outcome, common to every arm:** C08 `final_answer_joint_correctness`. It
  requires all endpoints and claims of a case to be correct, and it is computed the same
  way from answer-only and worked outputs.
  - Summarized per cluster within family; family is the inferential unit (sign tests and
    family-blocked intervals over families).
  - Responses that do not complete count as incorrect, and completion is also reported
    separately.
- **Co-primary, at the counterfactual-group level:** the number of registered
  counterfactual groups in which every member is complete and jointly correct, divided by
  **all registered groups**.
  - A group with any non-complete, unparseable or missing member counts as failed.
  - This deliberately differs from C08 statistics, which set `counterfactual_pass = None`
    for non-complete responses and report such groups as unobserved. Using C08's
    complete-groups denominator would favour arms that fail to complete.
  - C08's own statistic is reported alongside, but is not used for the decision.
- **Secondary, forward-only:** the counterfactual discrimination matrix of section 1, on
  identical answer-only sequences across arms. It is a diagnostic, not part of the
  co-primary outcome.
- **Worked arms only (C, D and E), reported separately and never pooled with the primary
  outcome:** verified worked scientific correctness.
  - C03 acceptance of the full derivation
  - C08 `mathematical_validity`, `intermediate_step_correctness`, `operand_grounding`,
    `scientific_assumptions` and `applicability`
  - representation order compliance

  These outcomes do not exist for A, B and F, so they cannot be cross-arm contrasts.

### Matching and controls

- Identical public TRAIN problem identities, prompts (C04 direct prompt) and seeded order
  (seed 943) across arms; singleton batches so example exposures and optimizer updates
  match; one epoch in the pilot.
- Identical native initialization and initial adapter fingerprint;
  `CheckpointedSftConfig`, LoRA rank 4, alpha 8, dropout 0.05 on `q_proj` and `v_proj`,
  learning rate 2e-4 with the existing schedule, FP32 adapters, four threads, monitored
  14 GiB process tree.
- Arm F uses the same matching as B.
- Record forwarded and supervised tokens, per-token NLL, update seconds and peak RSS per
  step. C04 and steps-first worked arms see about 2.9× the supervised tokens of B on the
  public derivations (compact about 1.0×); report
  this asymmetry and do not normalize it away.
- One training seed in the pilot (seed variance is unknown and stated); at least three
  seeds before any intermediate-scale claim.
- Held-out development families and compositional families as above; the RES-946
  reserve stays sealed.

### Diagnostics

Each is reported separately by arm, domain and generalization stratum, with clusters as
the unit:

- Mathematical correctness: C08 `mathematical_validity` and
  `intermediate_step_correctness`.
- Operand grounding: `operand_grounding`.
- Numerical correctness: endpoint magnitudes, units and signs.
- Symbolic equivalence: law endpoints by polynomial equation.
- Dimensional consistency: `polynomial_unit_signatures` and `_expression_dimension`.
- Assumption applicability: `scientific_assumptions` and `applicability`.
- Scientific claim preservation: `claim_preservation`.
- Appropriate refusal: `refusal`, plus over- and missed-refusal counts.
- Serialization compliance: representation-specific strict parse, including order.
- Completed response rate: EOS within the cap.
- Generalization: the four strata above.
- Computational cost: training seconds, tokens, decode seconds and memory.

A forward-only counterfactual likelihood matrix per development pair uses identical
answer-only target sequences for every model, as in section 1. It accounts for
teacher-forcing leakage and target-length asymmetry.

### Inference runtime, deadline and completion

Every arm uses the same runtime, the C04 direct prompt, greedy decoding and a
1,792-token cap. A response is complete only if it emits EOS within the cap and the
deadline, and then parses under its representation's strict parser. Incomplete responses
count as incorrect on the primary outcome.

**Native FP32 cannot run worked arms within the 550 s deadline.**

- At the measured 0.59–1.09 tokens/s, a 1,792-token cap needs 1,650–3,040 s.
- On the public derivations, a C04 or steps-first worked target needs 405–1,284 s at the
  median rate. 11 of 12 miss a 550 s deadline. Native C and D would therefore measure
  truncation, not reasoning.
- The earlier "about 100 h native free generation" figure ignored the deadline. It is
  withdrawn as a plan.

**Proposed runtime: gated Q8_0 serving.**

- The pinned llama.cpp revision (`0a59041a37667478c8dd35f5b37ed264455372ef`) ships
  `convert_lora_to_gguf.py`. Its `llama-server` loads LoRA adapters and scales them per
  request.
- The C05 Q8_0 profile measured 6.3–7.2 tokens/s at 2.2 GiB.
- Each PEFT adapter would be converted against the pinned native snapshot, with no new
  foundation-model download, and served on the pinned Q8_0 base.
- At 6.3 tokens/s the full 1,792-token cap takes about 284 s. Adding a prefill allowance
  of 25 s (the native worst first-token time; Q8_0 prefill is not yet measured) gives
  309 s. A 50% margin gives about 464 s. The deadline is set conservatively at
  **600 s per response**, a margin of about 94%.
- The 6.3–7.2 tokens/s rate was measured for the Q8_0 base *without* a LoRA adapter. The
  adapter-applied rate is unmeasured. A capped response fits in 600 s only at ≥ 3.2
  tokens/s, since (1,792 / 3.2) + 25 ≈ 585 s. The serving gate must therefore also measure
  adapter-applied decode speed and require at least 3.2 tokens/s. Only then does the cap,
  not the clock, bind.

**Equivalence gate, specified before use.** On fixed public sequences, compare native
FP32 plus PEFT against Q8_0 plus GGUF LoRA for every trained arm:

- teacher-forced per-token log-probabilities
- greedy-token agreement

Thresholds are fixed before the first comparison. If the gate fails, free generation is
not run for that arm. The fallback, FBGEMM dynamic int8 in PyTorch at 1.42 tokens/s, also
cannot finish capped worked responses within 600 s. It would support only the answer-only
arms (B and F) and the compact worked arm (E), and the deadline would have to be reported.

### Estimated cost (pilot, one seed)

Generation lengths are estimated from mean target lengths on the 12 public derivations:

| Target | Mean tokens |
| --- | --- |
| Steps-first answer-only (B) | ≈ 285 |
| C04 and steps-first worked (C, D) | ≈ 828 |
| Compact worked (E) | ≈ 280 |
| Compact answer-only (F) | ≈ 124 |
| Untouched model (A) | Assumed to reach the cap (1,792) as a bound |

| Item | Basis | Estimate |
| --- | --- | --- |
| Training, five trained arms, 128 updates each | Measured 0.058–0.117 s per forwarded token | Upper-band ≈ 23 h: B 3.2, C 6.9, D 6.9, E 3.2, F 2.0–2.6 (linear fit vs upper per-token band) |
| Forward-only counterfactual matrices | About 55 s per sequence evaluation | 6–8 h |
| Serving equivalence gate | Five adapters plus base, fixed sequences | 1–2 h |
| Free generation, 6 arms × 80 development items = 480 responses, Q8_0 | About 330,000 generated tokens at 6.3 tokens/s, plus ≤ 25 s prefill each | Expected ≈ 18 h; hard upper bound if every response hits the 600 s deadline ≈ 80 h |
| Free generation on native FP32 | — | Not proposed; worked arms cannot meet the deadline |

Prompts for the new families, and their target lengths, are not yet authored. Before
launch, all estimates must be recomputed from the frozen pilot corpus.

### Stopping rules (prospective)

- If the equivalence gate fails, stop free-generation comparisons on the accelerated
  runtime.
- If a representation's worked completion rate on development is below 50%, report it as
  non-completing and exclude it from worked-correctness comparisons. It stays in the
  primary outcome, where incomplete responses count as incorrect.
- Do not scale if neither D vs B nor E vs F improves the primary or co-primary outcome at
  the family level.
- Stop if over-claiming or missed refusals increase relative to A.

## 6. Limitations

The Phase 1 diagnostic covers one structural family and two variants in one cluster. It
measured conditional likelihoods of fixed answer-only sequences, including for the worked
adapter, and did not run free generation.
Representation measurements cover 12 public derivations. Throughput comes from a host
that other workloads were also using. The cost estimates are linear extrapolations. None
of this establishes scientific reasoning improvement.

## 7. Evidence references (owner-local, outside Git)

Each inventory below lists file checksums. The hash given is the SHA-256 of that
`SHA256SUMS` file.

| Evidence | Directory | Inventory SHA-256 |
| --- | --- | --- |
| Matched epoch (re-verified, unchanged) | `RES-947-matched-epoch.46kMms8M` | `61cfd9c81988ca2d61c8f059ec35076521c1c3f3e57a4f63d346c88b1a2b23d1` |
| Counterfactual likelihood diagnostic | `RES-947-counterfactual-likelihood.22mfFuAk` | `f0477b4dcdb03a0e389482f4ea19a508057823abf2da5f0f249093a3b5d82511` |
| Analysis replay, original vs corrected script (no model evaluation) | `RES-947-counterfactual-replay.fzhi7yV1` | `3b0a2adbd625b6689c22adb710e5f69d93d11c790d698fbecceb6611bd591102` |
| Representation measurement at `01cd206` (superseded) | `RES-947-representation-measurement.TBn0vOhi` | per-file sums retained |
| Representation measurement at `da3a5db` (reported here) | `RES-947-representation-measurement-r2.EeAzrNmF` | `719103499b3cc1534ddbf3b384b88156d445c06ff5ee6a1be256b2c2efba5982` |

The `01cd206` measurement put derivation support IDs into compact answer-only targets
(1,531 / 317 tokens). Independent review found this was not like-for-like with C04
answer-only supervision, and it was removed. The worked-form measurements did not change.
