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
- Peak process tree was 10.74 GiB. There were no stops and no gradients.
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

**Token-level decomposition.** The 28 prefix tokens before the first divergence are
identical across targets within a prompt and cancel exactly.

- **Sign token.** Each margin is dominated by the sign token `":` versus `":-`. Every model
  assigns a negative lower bound a log-probability of −11.9 to −13.6 nats in every cell,
  about 6×10⁻⁶ or less. Margin B is positive only because of this unconditional aversion
  to a negative number, not because the model resolved the residual bound.
- **Interaction.** The remaining interaction comes mainly from the digits of 0.012 m and
  the following law tokens: −2.19 (untouched), −1.83 (answer-only), −1.72 (worked). These
  respond to the prompt in the wrong direction. The diagnostic cannot say why; it does not
  show subtraction of the residual from the change.
- **Claim decision.** At the first divergent token the prefix is identical, so this is the
  cleanest claim readout. Log-odds of " establish" versus " do" moved toward
  " establish" under the wide residual, which is the wrong direction: +0.14 (untouched),
  +0.08 (answer-only), +0.09 (worked). Neither candidate is a top-3 continuation. The
  untouched model prefers " indicate" (p ≈ 0.75); both adapters prefer " are" and
  " indicate", a lexical adaptation shared by both arms. Both adapters lowered the
  log-odds by 0.24–0.46 under both prompts, which is a fixed shift, not prompt-conditioned.
- **Nuisance word.** The non-scientific " common" in `tB` costs 8.2–11.7 nats. It is
  prompt-independent and cancels in the combined margin, but it inflates the claim-region
  share of each individual margin.
- **Claim-conditioned sign.** The sign token comes after the claim, so it is
  teacher-forced on the claim and is not independent evidence. Changing the
  teacher-forced claim from "establish" to "do not establish" raises the negative-sign
  log-odds by 0.32–0.43 nats. Changing the prompt from `B` to `W` with the claim fixed
  raises it by only 0.20–0.36 nats. Training raised it about 1.0 nat uniformly. Neither
  adapter made the sign depend on the residual operand more than the untouched model
  did: prompt effect 0.36 → 0.30 (answer-only) and 0.28 (worked) under the "establish"
  claim.
- **Where the loss reductions came from.** On correct targets the reductions came from
  claim statement wording (−25 to −35 nats), JSON structure (−27 to −30), type tags (−5
  to −6), operands and operators (−7 to −10), and center and lower magnitudes (−1 to −5).
  The claim level and unit identity tokens are copied from the prompt at about zero NLL
  in every model and carry no evidence.

**Interpretation.** Both adapters learned the C04 serialization and claim wording and
lowered loss on the correct and counterfactual targets alike. Neither learned to make
the supported conclusion or the sign of the bound depend on the residual uncertainty.
The supervised loss reductions reported for the matched epoch therefore do not reflect
the uncertainty reasoning this family tests. The worked-solution adapter is not
distinguishable from the answer-only adapter on this diagnostic. The diagnostic covers
one structural family with two variants in one cluster, and it has no qualification or
selection authority.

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

Tests (`tests/test_res947_reason_representation.py`): all 12 public derivations
round-trip losslessly in both representations and verify; compact text expands to the
byte-identical C04 target; compact answers score identically to C04 answers under C08;
ten scientific mutations (magnitude, sign, unit, operand, operator, law operand, missing
assumption, claim support, claim level, dangling dependency) and counterfactual claim or
sign transplants between the two calibration variants are rejected by the verifier; 20
malformed inputs fail closed; encoding fails closed for registered operations and
out-of-scope unit identities.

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
731–1,393 tokens and dominate forwarded tokens; prompt compaction would be a separate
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
| 1. Signed multi-segment impulse and momentum | two-segment from rest (existing `cmj-forward`); three-segment braking/propulsion; nonzero initial velocity; inverse required propulsive impulse | Negative segment large enough that net impulse ≤ 0 (no take-off; rise refused); total-force impulse offered beside net impulse (operand grounding); segment sign flip | Exact rational momentum laws with initial velocity (new reviewed `Law`); sign-sensitive endpoint policy |
| 2. Forward and inverse ballistic mechanics | forward speed→rise; inverse rise→required take-off quantity; flight-time estimator with posture assumption; asymmetric take-off/landing (existing) | Posture differs at landing (flight-time estimator inapplicable); g stated vs unstated | Inverse speed needs a square root; restrict to `v²` endpoints or rational-root cases with a reviewed root witness in C03 (separate change) |
| 3. Dimensional analysis and physical consistency | select the dimensionally valid relation; diagnose an inconsistent relation; reject a non-coherent unit mix | `m` versus `m²` in the impulse-to-rise denominator; `J/(m g)` (units of time) versus `J²/(2 g m²)` | Existing `_expression_dimension`; bounded finding wording |
| 4. Shared and independent calibration offsets | shared additive offset (existing development family); independent offsets with stated bounds; unknown offset bound | Shared ↔ independent assumption with identical readings flips the conclusion | Interval arithmetic in exact fractions; claim policy per assumption |
| 5. Absolute error propagation and detectability | worst-case lower bound; decrease direction; detectable but below a stated practical threshold | Residual widened until the lower bound is negative; exact-zero lower bound (does not establish change) | Exact boundary handling (≤ 0 is not established) |
| 6. Identifiability and insufficient information | zero-velocity non-identifiable mass (existing); missing mass; two unknowns, one law | Supplying the missing quantity makes the endpoint identifiable | Identifiability witnesses; refusal codes with `missing` text |
| 7. Method comparability and scientific refusal | estimator switch (existing); protocol variant; bridging evidence with a stated agreement bound | Bridge evidence present vs absent | RES-70 comparability authority; refusal class and code |
| 8. Longitudinal change vs causal attribution | detected change with an intervention mentioned; non-detectable change (no "no effect" claim); confounded timeline | Large detected change still refuses causal attribution; absence of detection does not support "no effect" | Registered causal refusal; over-claim and over-refusal checks |

Two compositional families stay outside training: impulse → ballistic rise →
longitudinal change under a calibration bound, and identifiability inside a
comparability decision. Each primitive appears in training only separately.

### Generalization strata

- **Numerical substitution:** same template and decision, new values. Not transfer.
- **Parameter robustness:** same template, values crossing or approaching a decision
  boundary, or changing scale by orders of magnitude.
- **Structural generalization:** held-out family within a trained domain.
- **Compositional transfer:** held-out composition of separately trained primitives.

Counterfactual siblings and numerical descendants always share a cluster and split. Each
cluster needs at least one counterfactual whose supported answer differs, so
question-only and numeric-only shortcut audits keep label-disagreeing groups in every
domain.

### References, negatives and authority

- An independent exact-rational reference function per family, separate from the
  authored worked solution, plus registered-engine cross-checks where they exist
  (RES-69 absolute change, CMJ estimator comparability).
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
| Pilot | 24 new + 6 existing; per domain 2 train and 1 development family; 2 compositional development families | 2 per family | ~128 train, ~80 development | Four-arm single-seed CPU training is about 20 h; development has about 22 independent clusters, enough to estimate discordance and effect size, not to confirm |
| Intermediate | ~40 families (3 train, 2 development per domain) + 4 compositional | 3 per family | ~300 train, ~180 development | About 60 development clusters; an exact sign test detects a 75/25 split among about 24 discordant clusters at p ≈ 0.02 |
| Expanded | ≥ 60 families | ≥ 3 per family | 1,500–2,000 | Multiple seeds and GPU training; separately authorized |

## 5. Next controlled experiment

### Arms

| Arm | Supervision | Purpose |
| --- | --- | --- |
| A | Untouched pinned native Qwen3-1.7B | Reference |
| B | Answer-only, steps-first answer projection (endpoints then claims) | Matched answer control; claim follows its numbers |
| C | C04 worked (answer-first) | Existing representation |
| D | Steps-first worked | Primary worked arm; C vs D isolates order |
| E | Compact worked | Justified: C and D cannot complete within the measured decode budget, so completion would confound their comparison; D vs E isolates compaction at equal order. Activate only after independent review of the representation |

The primary contrast is D vs B. C vs D and D vs E are mechanism ablations. E vs B is
secondary because format also differs. A compact answer-only arm is added only if E
outperforms B, to separate format from worked supervision.

### Matching and controls

- Identical public TRAIN problem identities, prompts (C04 direct prompt) and seeded order
  (seed 943) across arms; singleton batches so example exposures and optimizer updates
  match; one epoch in the pilot.
- Identical native initialization and initial adapter fingerprint;
  `CheckpointedSftConfig`, LoRA rank 4, alpha 8, dropout 0.05 on `q_proj` and `v_proj`,
  learning rate 2e-4 with the existing schedule, FP32 adapters, four threads, monitored
  14 GiB process tree.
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

### Inference runtime and accelerated serving

All arms use one runtime, the C04 direct prompt, greedy decoding and a 1,792-token cap.
Native FP32 is too slow for complete worked generations: about 1 token/s, so roughly 100 h
for 400 development generations.

The pinned llama.cpp revision
(`0a59041a37667478c8dd35f5b37ed264455372ef`) ships `convert_lora_to_gguf.py`, and its
`llama-server` loads LoRA adapters and scales them per request. The C05 Q8_0 profile
measured 6.3–7.2 tokens/s at 2.2 GiB. The proposed path converts each PEFT adapter
against the pinned native snapshot, with no new foundation-model download, and serves
it on the pinned Q8_0 base.

Before use, a prospectively specified equivalence gate must hold on fixed public
sequences. It compares teacher-forced per-token log-probabilities and greedy-token
agreement between native FP32 plus PEFT and Q8_0 plus GGUF LoRA for every arm. The
fallback is FBGEMM dynamic int8 in PyTorch at 1.42 tokens/s.

### Estimated cost (pilot, one seed)

| Item | Native CPU | With gated Q8_0 serving |
| --- | --- | --- |
| Training, four trained arms, about 128 updates each | about 20 h (B ≈ 3.2, C ≈ 6.9, D ≈ 6.9, E ≈ 3.2) | unchanged |
| Forward-only development diagnostics | 6–8 h | — |
| Free generation, 5 arms × about 80 development items | about 100 h | about 15 h |
| Serving equivalence gate | — | 1–2 h |

### Stopping rules (prospective)

- Stop free-generation comparisons on the accelerated runtime if the equivalence gate
  fails.
- Stop a representation whose worked completion rate is below 50% on development.
- Do not scale if D and E show no improvement over B in cluster-level joint correctness
  and counterfactual discrimination.
- Stop if over-claiming or missed refusals increase relative to A.

## 6. Limitations

The Phase 1 diagnostic covers one structural family and two variants in one cluster.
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
| Representation measurement at `01cd206` (superseded) | `RES-947-representation-measurement.TBn0vOhi` | per-file sums retained |
| Representation measurement at `da3a5db` (reported here) | `RES-947-representation-measurement-r2.EeAzrNmF` | `719103499b3cc1534ddbf3b384b88156d445c06ff5ee6a1be256b2c2efba5982` |

The `01cd206` measurement put derivation support IDs into compact answer-only targets
(1,531 / 317 tokens). Independent review found this was not like-for-like with C04
answer-only supervision, and it was removed. The worked-form measurements did not change.
