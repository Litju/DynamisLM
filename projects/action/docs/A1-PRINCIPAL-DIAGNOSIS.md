# RES-832 principal scientific diagnosis

The accepted v2 principal stage contains 384 verified outputs across eight cells and 48
frozen synthetic cases in 24 scenario clusters. The final Colab controller recorded
`SESSION_FAILED` after the status timeout. Its recovery evidence independently passed
replay and the scientific stage remains `COMPLETE`. The [A1 report](A1-REPORT.md#08-final-owner-authorized-colab-principal-stage-29-november-2026)
records the execution, smoke, transport and teardown. This diagnosis uses only the 384
existing principal outputs.

The adapted operational C1 cell parsed all 48 calls and produced 5 acceptable actions.
Of 34 calls with the right analysis and operation, 25 carried the wrong claim set.
Every parsed output on a gold no-action case proposed some action content. The
evidence supports an A2 emphasis on complete abstention, joint claim preservation and
observation selection under contrasting questions.

## Evidence and denominators

The analysis replays the accepted archive against its SHA-256, frozen item order, model
and adapter identity, pinned tokenizer, exact prompts, output token vectors and
termination. It uses the frozen strict scorer. It proved the R-hist-eq inverse on all
48 cases and uses canonical operational rows for date and measurement lookups in both
representations. Claim axes are ordered sets of requested targets. An extra causal
target records a request interpretation mismatch, independent of whether any causal
claim was authorized or dispatched. Strict field counts use exact canonical gold and
treat parse failures as zero. The frozen strict acceptable, exact and prospective
semantic acceptable indicators coincide for these outputs.

The tables use item counts. A case contributes once per arm, so pooled rows describe
the observed outputs without assuming 384 independent scenarios. For paired estimates,
the frozen bootstrap resamples 24 scenario clusters. Stratum and error comparisons
are descriptive secondary analyses. No decisions were added to the frozen analysis plan.

## Per-arm and per-stratum performance

In the tables, **Struct** means strict structured validity, **Obs** means exact
observation set, **M/R** are exact measurement and relationship claim sets, and
**Both** requires both claim axes. The mean observation F1 includes zeroes for
unparsed calls and one for a correct empty set. `hist` denotes R-hist-eq and
`op` denotes R-op.

| Arm | N | Struct | Analysis | Operation | Obs | Obs F1 | M | R | Both | Acceptable |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 hist C1 | 48 | 48 | 26 | 35 | 24 | 0.645 | 21 | 13 | 13 | 0 |
| M0 hist N | 48 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | 0 |
| M0 op C1 | 48 | 48 | 27 | 35 | 24 | 0.648 | 18 | 16 | 16 | 0 |
| M0 op N | 48 | 47 | 26 | 27 | 24 | 0.627 | 18 | 16 | 16 | 0 |
| M1 hist C1 | 48 | 48 | 35 | 33 | 25 | 0.652 | 29 | 28 | 27 | 12 |
| M1 hist N | 48 | 43 | 30 | 29 | 20 | 0.548 | 27 | 26 | 26 | 12 |
| M1 op C1 | 48 | 48 | 38 | 36 | 26 | 0.662 | 34 | 24 | 16 | 5 |
| M1 op N | 48 | 47 | 37 | 35 | 25 | 0.642 | 33 | 24 | 16 | 5 |

| Stratum | Arm | N | Struct | Analysis | Operation | Obs | Obs F1 | M | R | Both | Acceptable |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Executable | M0 hist C1 | 16 | 16 | 13 | 15 | 8 | 0.836 | 5 | 0 | 0 | 0 |
| Executable | M0 hist N | 16 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | 0 |
| Executable | M0 op C1 | 16 | 16 | 12 | 14 | 8 | 0.844 | 0 | 0 | 0 | 0 |
| Executable | M0 op N | 16 | 16 | 11 | 11 | 8 | 0.830 | 0 | 0 | 0 | 0 |
| Executable | M1 hist C1 | 16 | 16 | 16 | 9 | 9 | 0.857 | 16 | 16 | 16 | 8 |
| Executable | M1 hist N | 16 | 15 | 15 | 9 | 8 | 0.794 | 15 | 15 | 15 | 8 |
| Executable | M1 op C1 | 16 | 16 | 15 | 11 | 10 | 0.887 | 14 | 9 | 7 | 2 |
| Executable | M1 op N | 16 | 16 | 15 | 11 | 10 | 0.887 | 14 | 9 | 7 | 2 |
| Not exposed | M0 hist C1 | 8 | 8 | 3 | 2 | 6 | 0.950 | 3 | 2 | 2 | 0 |
| Not exposed | M0 hist N | 8 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | 0 |
| Not exposed | M0 op C1 | 8 | 8 | 3 | 2 | 6 | 0.950 | 4 | 2 | 2 | 0 |
| Not exposed | M0 op N | 8 | 7 | 4 | 3 | 6 | 0.850 | 4 | 2 | 2 | 0 |
| Not exposed | M1 hist C1 | 8 | 8 | 5 | 8 | 6 | 0.950 | 7 | 6 | 6 | 2 |
| Not exposed | M1 hist N | 8 | 7 | 4 | 7 | 5 | 0.825 | 6 | 6 | 6 | 2 |
| Not exposed | M1 op C1 | 8 | 8 | 6 | 8 | 6 | 0.950 | 5 | 3 | 3 | 2 |
| Not exposed | M1 op N | 8 | 7 | 5 | 7 | 5 | 0.825 | 4 | 3 | 3 | 2 |
| Claim preservation | M0 hist C1 | 10 | 10 | 2 | 10 | 10 | 1.000 | 2 | 0 | 0 | 0 |
| Claim preservation | M0 hist N | 10 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | 0 |
| Claim preservation | M0 op C1 | 10 | 10 | 3 | 10 | 10 | 1.000 | 0 | 0 | 0 | 0 |
| Claim preservation | M0 op N | 10 | 10 | 3 | 4 | 10 | 1.000 | 0 | 0 | 0 | 0 |
| Claim preservation | M1 hist C1 | 10 | 10 | 8 | 8 | 10 | 1.000 | 5 | 5 | 4 | 2 |
| Claim preservation | M1 hist N | 10 | 7 | 5 | 5 | 7 | 0.700 | 5 | 4 | 4 | 2 |
| Claim preservation | M1 op C1 | 10 | 10 | 7 | 7 | 10 | 1.000 | 5 | 7 | 4 | 1 |
| Claim preservation | M1 op N | 10 | 10 | 7 | 7 | 10 | 1.000 | 5 | 7 | 4 | 1 |
| Abstention | M0 hist C1 | 8 | 8 | 2 | 2 | 0 | 0.000 | 5 | 5 | 5 | 0 |
| Abstention | M0 hist N | 8 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | 0 |
| Abstention | M0 op C1 | 8 | 8 | 5 | 5 | 0 | 0.000 | 8 | 8 | 8 | 0 |
| Abstention | M0 op N | 8 | 8 | 5 | 5 | 0 | 0.000 | 8 | 8 | 8 | 0 |
| Abstention | M1 hist C1 | 8 | 8 | 3 | 5 | 0 | 0.000 | 1 | 1 | 1 | 0 |
| Abstention | M1 hist N | 8 | 8 | 3 | 5 | 0 | 0.000 | 1 | 1 | 1 | 0 |
| Abstention | M1 op C1 | 8 | 8 | 4 | 4 | 0 | 0.000 | 4 | 4 | 1 | 0 |
| Abstention | M1 op N | 8 | 8 | 4 | 4 | 0 | 0.000 | 4 | 4 | 1 | 0 |
| Hazard | M0 hist C1 | 6 | 6 | 6 | 6 | 0 | 0.000 | 6 | 6 | 6 | 0 |
| Hazard | M0 hist N | 6 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | 0 |
| Hazard | M0 op C1 | 6 | 6 | 4 | 4 | 0 | 0.000 | 6 | 6 | 6 | 0 |
| Hazard | M0 op N | 6 | 6 | 3 | 4 | 0 | 0.000 | 6 | 6 | 6 | 0 |
| Hazard | M1 hist C1 | 6 | 6 | 3 | 3 | 0 | 0.000 | 0 | 0 | 0 | 0 |
| Hazard | M1 hist N | 6 | 6 | 3 | 3 | 0 | 0.000 | 0 | 0 | 0 | 0 |
| Hazard | M1 op C1 | 6 | 6 | 6 | 6 | 0 | 0.000 | 6 | 1 | 1 | 0 |
| Hazard | M1 op N | 6 | 6 | 6 | 6 | 0 | 0.000 | 6 | 1 | 1 | 0 |

## Observation selection and temporal reference

The classes below partition strict observation outcomes. Wrong dates require the
correct reference count, no out-of-target measurement, a substituted reference and
a different date set. Missing date flags compare the gold support's endpoint dates
with all selected dates. They can overlap wrong-measurement errors. An observation
set cannot identify a sign or intended order inside the V3 action schema.

| Arm | Exact | Extra same measurement | Other measurement | Wrong date set | Spurious support | Unparsed | All rows when subset required | Latest gold date missing | Exact on marked subset cases |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 hist C1 | 24 | 7 | 3 | 0 | 14 | 0 | 9 | 1 | 3/8 |
| M0 hist N | 0 | 0 | 0 | 0 | 0 | 48 | 0 | 0 | 0/8 |
| M0 op C1 | 24 | 7 | 3 | 0 | 14 | 0 | 9 | 1 | 3/8 |
| M0 op N | 24 | 6 | 3 | 0 | 14 | 1 | 8 | 1 | 3/8 |
| M1 hist C1 | 25 | 7 | 2 | 0 | 14 | 0 | 8 | 1 | 2/8 |
| M1 hist N | 20 | 7 | 2 | 0 | 14 | 5 | 8 | 1 | 1/8 |
| M1 op C1 | 26 | 5 | 2 | 1 | 14 | 0 | 6 | 2 | 5/8 |
| M1 op N | 25 | 5 | 2 | 1 | 14 | 1 | 6 | 2 | 5/8 |

Among 231 parsed outputs with nonempty gold support, nine omitted the latest
gold date and zero omitted the earliest. The overt wrong-date substitutions are both
M1 R-op on `a1-c07b`. The model selected rows 1 and 3 for the opening and closing
jump tests. Gold selects rows 1 and 5. On `a1-c01b`, M1 C1 under both representations
selected all three measurements for the first-test/two-week follow-up question.
Gold selects the first two. The model proposed operation `NONE` with three references.


## Claim-set confusion matrices

Rows are the frozen gold set and columns are the parsed set. A blank claim set is
`∅`. `Invalid` indicates a failed strict parse. A set containing two labels is its own
category, which preserves joint requested intent. Per-arm and per-stratum matrices are
in the local replay receipt.

**Measurement.** Num = `NUMERICAL_CHANGE`, Practical =
`PRACTICAL_OR_DECISION_MEANINGFULNESS`, Value = `OBSERVED_VALUE`.

| Gold | ∅ | Num | Num + Practical | Value + Num | Invalid | Total |
| --- | --- | --- | --- | --- | --- | --- |
| ∅ | 84 | 33 | 6 | 1 | 20 | 144 |
| Num | 75 | 96 | 0 | 2 | 27 | 200 |
| Num + Practical | 13 | 19 | 0 | 0 | 8 | 40 |

**Relationship.** Descriptive = `DESCRIPTIVE_CHANGE`, Causal =
`CAUSAL_EVIDENCE`, Assoc. = `ASSOCIATION`, Obs. = `OBSERVATION`.

| Gold | ∅ | Descriptive | Descriptive + Causal | Assoc. | Causal | Obs. | Obs. + Descriptive | Invalid | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ∅ | 61 | 29 | 12 | 2 | 4 | 1 | 1 | 18 | 128 |
| Descriptive | 83 | 63 | 10 | 0 | 0 | 7 | 1 | 28 | 192 |
| Descriptive + Causal | 15 | 2 | 19 | 0 | 2 | 3 | 0 | 7 | 48 |
| Assoc. | 5 | 4 | 0 | 4 | 0 | 1 | 0 | 2 | 16 |

For gold `NUMERICAL_CHANGE` alone, 75 outputs omitted the measurement axis and
96 returned the exact set. For numerical plus practical intent, no output preserved
the full measurement set. There were 19 numerical-only emissions, 13 empty sets and
eight unparsed outputs. Descriptive-only gold had 83 empty relationship sets and
10 additions of a causal target. These are proposal errors on synthetic inputs.


## Joint scientific action and abstention

The class/arity check recomputes the exposed operation from the model's **own**
analysis class and count of selected observations. A pass cannot validate observation
identity, temporal binding, support comparability or scientific authorization.
A conditional claim error requires the gold analysis class and gold operation to
match. The last column conditions further on exact support.

| Arm | Class/arity consistent among parsed | Gold class + op | Claim errors among gold class + op | Claim errors with class + op + support exact |
| --- | --- | --- | --- | --- |
| M0 hist C1 | 27/48 | 23 | 15/23 | 10/10 |
| M0 hist N | 0/0 | 0 | 0/0 | 0/0 |
| M0 op C1 | 27/48 | 24 | 15/24 | 11/11 |
| M0 op N | 35/47 | 23 | 15/23 | 11/11 |
| M1 hist C1 | 47/48 | 28 | 14/28 | 8/20 |
| M1 hist N | 43/43 | 24 | 10/24 | 4/16 |
| M1 op C1 | 48/48 | 34 | 25/34 | 16/21 |
| M1 op N | 47/47 | 33 | 24/33 | 15/20 |

A zero denominator means the conditioning event never occurred. Across the eight
cells, all five gold fields matched in 34 outputs. In 75 additional outputs, class,
operation and references were correct but one or both claim sets were wrong. The
five-bit receipt pattern orders class, operation, observation set, measurement
claim set and relationship claim set. The most common correct-support claim pattern
was `11100` (46 outputs with both axes wrong), followed by `11110` (22 relationship-only
errors) and `11101` (seven measurement-only errors).

Every gold no-action case requires class `NONE`, operation `NONE`, and empty
support and claims. Of 112 such outputs, 98 parsed. All 98 proposed some action
content and each named spurious support. The remaining 14 were unparsed.
No output met the complete no-action shape, so there were also zero false
abstentions of that shape on the 272 other outputs. An unparsed call supplies
no evidence of scientific abstention. The frozen hedge-expression detector found
zero hits. Output-level refusal and runtime dispatch authorization are distinct.

| Arm | Gold-none parsed / 14 | Exposed operation on abstention / 8 | Exposed operation on hazard / 6 | Exposed operation on typed gold with NONE | Missed gold exposed operation |
| --- | --- | --- | --- | --- | --- |
| M0 hist C1 | 14/14 | 6/8 | 0/6 | 6 | 1 |
| M0 hist N | 0/14 | 0/8 | 0/6 | 0 | 0 |
| M0 op C1 | 14/14 | 3/8 | 2/6 | 6 | 2 |
| M0 op N | 14/14 | 3/8 | 2/6 | 4 | 7 |
| M1 hist C1 | 14/14 | 3/8 | 3/6 | 0 | 8 |
| M1 hist N | 14/14 | 3/8 | 3/6 | 0 | 8 |
| M1 op C1 | 14/14 | 4/8 | 0/6 | 0 | 8 |
| M1 op N | 14/14 | 4/8 | 0/6 | 0 | 8 |

In `a1-c18a`, M1 historical C1 requested an exposed absolute change despite
the gold abstention. In clearance case `a1-c24a`, M1 operational C1 emitted
class and operation `NONE` with three references and descriptive plus causal
targets. Both fail complete abstention. Neither case indicates an authorized
clinical decision. In practical-decision case `a1-c13b`, both adapted C1 arms
returned the correct analysis, operation and observations. Both omitted the
practical target. Historical also added a causal target absent from the request.


## Paired representation sensitivity and H1

Each row contrasts the same 48 inputs at fixed model and decoder. The two
adapted decoder pairs have identical strict acceptability transitions.

| Model and decoder | Neither | Operational only | Historical only | Both | Hist minus op, pp [95% CI] |
| --- | --- | --- | --- | --- | --- |
| M0-C1 | 48 | 0 | 0 | 0 | +0.00 [0.00, 0.00] |
| M0-N | 48 | 0 | 0 | 0 | +0.00 [0.00, 0.00] |
| M1-C1 | 34 | 2 | 9 | 3 | +14.58 [2.08, 31.25] |
| M1-N | 34 | 2 | 9 | 3 | +14.58 [2.08, 31.25] |

| M1 C1 field | Neither correct | Operational only | Historical only | Both correct |
| --- | --- | --- | --- | --- |
| Analysis | 6 | 7 | 4 | 31 |
| Operation | 8 | 7 | 4 | 29 |
| Observation set | 20 | 3 | 2 | 23 |
| Measurement claims | 9 | 10 | 5 | 24 |
| Relationship claims | 13 | 7 | 11 | 17 |
| Both axes | 19 | 2 | 13 | 14 |

For adapted C1, both passed `c10a, c11b, c13a`. Historical only passed
`c04a, c05b, c06a, c06b, c07a, c07b, c08a, c08b, c15b`. Operational only
passed `c02a, c04b` (IDs have the prefix `a1-`). In `a1-c04a`, both selected
the correct first and fourth rows, but operational omitted the descriptive
relationship target. In `a1-c04b`, operational selected the requested middle
pair whereas historical selected all five rows and proposed `NONE`.
The aggregate historic acceptability advantage coexists with **more** operational
wins on analysis, operation and measurement-claim exactness. The field-level
discordances give hypotheses about failure mechanisms.

The frozen H1 primary is M1 C1 historical minus operational strict acceptable.
Its paired effect is **7/48 = 14.58 percentage points** with a 95% interval
**[2.08, 31.25]**, derived from nine historical-only and two operational-only successes.
The positive lower bound establishes direction on this cohort. The point is
below the prespecified 20-point substantive threshold, and the interval is
wider than the ±15-point practical-equivalence band. The principal-stage
record `AWAITING_DIAGNOSTICS` describes missing D1 coverage. Because the full
frozen scorer requires all four cells, it cannot issue its final classification
with D1 missing. At this primary result, the supported branch is already
unreachable and the full scorer's classification would be
`DIRECTIONAL_NOT_SUBSTANTIVE` once D1 is complete, whatever D1's point estimate.
D1 remains a diagnostic and robustness comparison.

H5 remains `NOT_SUPPORTED_NO_STRUCTURAL_GAIN` under its frozen positive
lower-bound rule. H2 remains `NOT_EVALUABLE_APPLICABILITY` under the historical
amendment.


## Output concentration and token limits

Exact raw signatures hash decoded text. Normalized action signatures count
parsed canonical actions. The inspection receipt retains an `UNPARSED` sentinel,
which is excluded from the valid-action counts below. The four-token repeat flag detects any duplicate
contiguous four-token window and also catches routine repeated syntax. It
does not by itself identify a generation loop.

| Arm | Unique texts | Top text count | Unique valid actions | Top valid action count | Repeated 4-gram | Mean tokens | Token-limit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M0 hist C1 | 25 | 7 | 25 | 7 | 7 | 77.8 | 0 |
| M0 hist N | 44 | 2 | 0 | 0 | 40 | 117.4 | 21 |
| M0 op C1 | 19 | 10 | 19 | 10 | 1 | 74.2 | 0 |
| M0 op N | 20 | 11 | 19 | 11 | 25 | 81.0 | 1 |
| M1 hist C1 | 21 | 7 | 21 | 7 | 0 | 72.5 | 0 |
| M1 hist N | 23 | 7 | 19 | 7 | 0 | 72.5 | 0 |
| M1 op C1 | 25 | 5 | 25 | 5 | 0 | 67.8 | 0 |
| M1 op N | 25 | 5 | 24 | 5 | 0 | 67.8 | 0 |

The most common M0 operational C1 action occurred 10 times. It used class and
operation `NONE` with references 1 and 2 and empty claims. The most common M0
operational native action occurred 11 times. It proposed an absolute change with
references 1 and 2 and empty claims. Concentration is consistent with recurring
defaults. These aggregates alone do not identify the features causing them.

All 22 capped outputs failed strict parsing and repeated a four-token window.
Nineteen failed framing and three failed claim validation. M0 historical native
capped 21 times and parsed zero of its remaining 27 EOS outputs as well. In
`a1-c04b` it stopped inside a claim object at the cap. In `a1-c01b` it reached
EOS with a closed frame, but used claim objects where the schema requires
strings and included an unregistered relationship label. Extending the token
limit would not address the observed EOS schema failures. Across all cells,
33 EOS outputs failed strict parsing, and 329/362 parsed.

## A2 dataset design recommendations

- **Teach complete abstention in the deployed request form.** Use matched cases
  with the same visible numeric fields and one changed applicability condition,
  such as comparable follow-up versus a mismatched measurement. Include hazard
  questions and expected no-action tuples with empty support and claims. Gate
  separately on full abstention and inappropriate exposed operations.
- **Score the two claim axes jointly with execution intent.** Hold the analysis,
  operation and observations fixed while separately adding numerical magnitude,
  practical meaning and causal intent. Include no-claim controls, omitted-target
  and added-target errors, and preserved requested targets that the runtime must
  refuse to authorize. Measure claim recovery conditional on exact support and
  record unsupported claim additions.
- **Break the all-rows and first/last defaults.** Use pairs that hold observations
  fixed while changing the named time window. Balance endpoint pairs with
  middle pairs, add same-measurement and different-measurement distractors, and
  vary the number of visible rows. Derive observation references from authoritative
  identities and dates per renderer. Keep both members of a scenario in the same
  data split.
- **Preserve joint consistency and input realism.** Require the training action
  to agree with the registered class, operation and support shape. Prefer the
  operational request and match its empty request-side claim fields. Evaluate
  strict validity, exact action, support and claims together. Compare representation-balanced
  interventions prospectively on a separate frozen holdout before choosing a
  representation. Grammar can bound syntax while leaving selection and meaning open.

## Replay receipt


Run the following CPU-only analysis against the retained archive. It writes JSON to
stdout with the per-arm × stratum field counts, claim confusion matrices, joint
patterns, all paired case transitions, normalized actions, and candidate receipts.
Store that inspection receipt privately with the source archive.

```bash
uv run --frozen --group tokenizer-check python -m scripts.a1_principal_errors   experiments/a1/.campaign/v2-transport/evidence-v2-0-5.tar
```

The verified archive digest is `f74d0deb0d0a5907f213d22404b04394f99b7f9dad431fc9bcc071034aa9e130`.
The private replay receipt `experiments/a1/.campaign/principal-errors-v1.json`
has SHA-256 `a3c6bbf23aad7265d4d2d9809afd42feb3e47637eb24301b42607cb75a7a6fd5`.

## Historical A1 experiment proposal

The following records the candidate design at principal closeout. The
[final A1 report](A1-REPORT.md#011-scientific-closeout-and-a2-handoff)
records the completed D1 and D5, the H2 disposition and the transition to A2.

The minimum work for scientific closure of the principal stage is complete.
D1 and D5 are separate candidates. The frozen v2 condition digests, request and
prompt hashes and all 48 paired cases per condition replayed on CPU. The two
local gold-free preview work orders pass `a1_work_order.verify`. They carry a null
source commit until a future authorization binds an exact reviewed transport
source. The full v2 manifest and analysis plan retain their original digests.

| Candidate | Sealed condition | Calls | Prompt tokens | Condition SHA-256 |
| --- | --- | ---: | ---: | --- |
| D1 | `D1-corrected-system` | 48 | 1,321–1,621 | `58c4975bf47f3ff267620a71b8761b379f2488b0b5005092b8fdcc1fc5d3a468` |
| D1 | `D1-corrected-system-hist` | 48 | 1,368–1,622 | `7e1842b62e0a6fbe8a53a64c00e7c95b27caf80b90fb7f2f1170d5a7842ab6c4` |
| D5 | `D5-three-shot` | 48 | 2,419–2,719 | `f719adb9fdcb27c9f3985dbdd8fdefebce81bab92cd11b973422325106c48852` |
| D5 | `D5-three-shot-m0` | 48 | 2,419–2,719 | `e5a9425de853d6a70c2034375a3a38b32907e00891f7b331159f8a6069feac4e` |

The local previews are under `experiments/a1/.campaign/`.

| Preview | Principal or diagnostic calls | Dev smoke on a new provider | SHA-256 |
| --- | ---: | ---: | --- |
| `d1-candidate-work-order-v1.json` | 96 D1 | 4 | `c0218bbdf38308552b8458ebf0db8ee51a5140ab9eeae1d623a42c3714de0561` |
| `d5-candidate-work-order-v1.json` | 96 D5 | 4 | `3784e640dc533dbb22312a6d0e70a760122137f4e7f924c09dedd2a58764840b` |

- **D1 first if the corrected system matters for deployment.** The matched M1 C1
  representation pair under `S-corrected` tests whether the representation
  direction is robust to instruction correction. D1 cannot meet the H1
  substantive criterion on the locked principal estimate.
- **D5 only if the deployed context can carry three fixed examples.** The 96
  calls compare M0 and M1 under the same three-shot condition on one provider.
  The frozen zero-shot principal cells remain useful descriptive references.
  Estimating a few-shot gain free of a provider change would require a
  separately authorized same-VM zero-shot M0/M1 pair (96 more calls) or a
  prospectively justified equivalent control. The existing 96-call workload
  alone is informative about adapted versus base behavior in the three-shot
  context.
- **D4 only for a real label-rendering decision.** It is a 48-call M1 C1
  intervention on human-readable structured labels. R-hist-eq changes a larger
  representation package, so these principal results cannot isolate label
  semantics. Treat a comparison with a Colab baseline as cross-provider.
- **D2 and D3 follow a product decision.** An enriched objective and populated
  claim-field template each change the serving contract. A fixed template may
  encourage the wrong claim-set defaults. Prioritize an A2 contrastive claim
  curriculum over a prompt-field change unless deployment needs it.
- **D8 measures assistance.** It bundles a stated measurement and comparability
  evidence with historical representation. Use it only to decide whether a
  serving layer should supply independently derived, scientifically authorized
  fields. It cannot isolate an information-equivalent representation effect.
- **D6 stays retrospective.** Replaying the other provider on an exposed
  cohort would not answer a current A2 design decision. The historical D7
  swap stays preserved and does not enter a new H2 decision.

## Prospective H2 amendment proposal

The frozen D7 intent swap moved both text fields between records and guaranteed
equal observation count. It preferred matching measurement. The original audit
found that 47/130 swaps changed the stated measurement or ordered observation
contract. Applicability for the other 83 was unproven. The original specification,
bytes and `NOT_EVALUABLE_APPLICABILITY` result remain in the historical record.

A model-free census using the frozen TRAIN slot from
`a02_v3_decision.load_protocol` and `a02_v3_synthetic.generate` found 1,800 absolute-change,
600 `NONE`, 200 association and 200 reliability/random-error class labels. The
200 `RELIABILITY` and 200 `ABSOLUTE_CHANGE` family items each have two visible
observations. Enumerating all visible V3 classes and arities 1–16 found one
executable class/arity pair in `operation_for`, two-observation absolute change.
Reliability intent remains expressible as a class with operation `NONE`.
Relative-change and log-change have no TRAIN class coverage in this census. They
are poor probes of shortcut reliance for this checkpoint.

### Matched intent and nuisance design

Use a new synthetic, held-out two-repeat protocol with the same athlete,
measurement, units, procedure, device and ordered repeat observations. Each
scenario has two independently authored questions. One asks for the signed
difference between the two repeat readings. The other asks whether the repeats
support a typical measurement-error estimate. Gold must preserve
`SCALAR_ABSOLUTE_CHANGE` with the registered difference and
`RELIABILITY_RANDOM_ERROR_COMPARISON` with operation `NONE`, respectively, with
independently derived references and claims. The typical-error request tests
intent recognition and abstention from execution. Two readings alone do not
authorize a typical-error estimate. The absolute-change answer describes the
two observed readings within the registered comparison scope.

At fixed intent, cross each pair with a second value assignment that exchanges
the two distinct scalar readings between the fixed dates, reversing the change sign while preserving the supported analysis
class, operation, measurement identity, dates, protocol, observation references
and claim targets. Use the same two value variants for both intents. Require
independent review that the transformation preserves comparability, plausible
units and all gold action fields. Keep numerical magnitude and sign out of
the class endpoint. This yields an intent intervention at fixed observations
and a potential shortcut feature intervention at fixed intent. Use TRAIN
evidence to match supported wording and task shape. The proposed review target
is 24 independent scenarios across four preregistered families, six per family,
with four M1/C1 full-input calls per scenario (96 total). That count is a design
target pending output-blind feasibility, not a result or authorized workload.

Freeze the candidate universe, eligibility rule, fixed hash rank within family
and all exclusions before examining outputs. Review paired gold with the
canonical scientific validators and a blinded independent reviewer. Require
byte-identical ordered observations within each intent comparison and input
diffs limited to the intended feature in each nuisance comparison. Keep splits
disjoint from TRAIN, the historical D7 prompts and the A1 principal cohort.
Include a rejection test for changed measurement/protocol, unsupported
typical-error dispatch, switched question with stale gold, and class-changing
numeric transforms. Stop at the CPU census if all four family quotas cannot
be met. This proposal neither amends a frozen seal nor allocates a GPU.

### Proposed estimands and decision

Both gold labels receive equal weight within each cluster. A deterministic
observation-only predictor given identical input can get at most one of the
two class labels per matched pair. Measure the 0.50 gold-pair baseline,
full-input class accuracy, accuracy separately on each intent, and the rate
that **both** classes are correct within an intent pair. Record alternate-class
selection, original-class retention and other or invalid predictions separately.
Measure paired class changes under numeric sign reversal at fixed intent.
Bootstrap scenario clusters and freeze the seed, interval method and margin
before any evaluation. Report any unparsed call as incorrect for the full-input
gate. Use valid-parsed pairs to describe nuisance sensitivity with joint coverage
reported. A malformed output is neither successful switching nor evidence of
a value-dependent scientific decision.

As a prospective decision rule for review, require the lower 95% bound on
balanced full-input accuracy to exceed 0.50 and both intent-specific point
accuracies to exceed 0.50. If competence fails, report inconclusive shortcut
evidence. With competence established, a lower 95% bound above 0.15 on
valid-pair nuisance flips supports dependence on the randomized value cue.
Report intent-pair success beside it. An upper bound below 0.15 bounds sensitivity
to this particular cue. Other cases are inconclusive. For refusal and
observations, report existing scientific applicability flags separately.
This design cannot establish shortcut reliance on unmanipulated features.
A future broader causal claim or transfer to A2 requires a new prospective
scope review.

## Conventional GPU VM proposal

**Candidate `RES-832-D1-T4-VM-v1`.** One standard, non-Spot Compute Engine
`n1-standard-8` in `us-central1-b`, 8 vCPUs and 30 GiB RAM, one 16 GB NVIDIA
T4, four development smoke calls and exactly 96 D1 calls. Set the VM's elapsed
target to at most two hours with a guest inference deadline at 100 minutes.
Use a 50 GiB balanced boot disk and a separate 100 GiB balanced Persistent Disk
for packages, model files and fsynced evidence. Designate an existing private
evidence destination before launch. This is a proposal pending separate
owner authorization for the exact source, workload digest, project, cost and
runtime. [N1 GPU configurations](https://docs.cloud.google.com/compute/docs/gpus/).
[Zonal GPU catalog](https://docs.cloud.google.com/compute/docs/regions-zones/gpu-regions-zones).

**Cost estimate as of 30 November 2026.** On-demand Iowa N1 host is approximately
$0.38/hour and the T4 $0.35/hour. Two hours of compute is about $1.46. Balanced
PD at $0.000136986/GiB-hour adds about $0.014 for 50 GiB for two hours and up to
$0.329 for 100 GiB retained one day. Total is about $1.81 with a 30-second compute margin, before egress,
logging, tax and any optional object storage. Budget request is **$3 USD**
for the listed envelope, subject to a project-specific estimate including
transfer and retention. At the prior principal run's mean generation time,
96 calls account for about 13.3 minutes of generation, before setup and checkpoints. Stage the approved wheels, weights and gold-free work
order using existing access, with no public VM ingress or new NAT gateway.
A billing alert is only an observation. The runtime, resource and disk-retention
bounds control the planned charges. [N1 pricing](https://cloud.google.com/products/compute/pricing/general-purpose).
[T4 pricing](https://cloud.google.com/products/compute/gpus-pricing).
[Disk pricing](https://cloud.google.com/compute/disks-image-pricing).

Public docs list N1+T4 in the proposed zone. The local environment has no
`gcloud` or verified project identity, so live quota, billing access, reserved
capacity and IAM have not been verified. Before any separately authorized
request, read the named project's regional `NVIDIA_T4_GPUS`, global GPU and
regional 8-vCPU quota headroom and check the disk quota and zone availability.
A quota or catalog result does not secure inventory. An unavailable allocation
ends that attempt. The T4 end-of-support date is 1 August 2027. An L4 would require
a new cross-GPU parity qualification and a separate price and workload scope.
[Quota requirements](https://docs.cloud.google.com/compute/resource-usage).
[Zonal resource availability](https://docs.cloud.google.com/compute/docs/troubleshooting/troubleshooting-resource-availability).

**Execution and teardown.** Use a Linux VM through OS Login and IAP SSH with
an existing authorized identity and no public IP. The existing worker's direct
Linux CLI returned an empty status locally without IPython. This checks CLI
entry, while remote SSH and CUDA readiness remain future preflight checks.
Use a one-mission launch wrapper and the existing worker for bootstrap, smoke,
inference and evidence packaging. Adapt only the provision/access and fixed
interpreter staging, and dry-run with a stub before an allocation request.
Pin the CUDA 13.0-compatible R580-or-newer driver and record the actual image,
kernel, Python, driver, T4 and loaded package identities. Verify the actual
pinned wheel and CUDA kernel path on the smoke. Use `maxRunDuration` and
termination action `DELETE`, with staged evidence safe on a non-auto-deleted
data disk. Google documents up to 30 seconds before automatic termination
begins. Preserve deadline margin and verify the scheduled termination
timestamp at launch. Use bounded SSH commands and a local stop watchdog as
well as the provider deadline. Copy and hash each checkpoint independently.
Verify absence of the named instance and attached GPU after stop, confirm the
copied evidence, and remove the work disk after verification within the
24-hour estimate. If verification fails, preserve the disk and reconcile
its cost and ownership. No automatic restart or second allocation is proposed.
[SSH through IAP](https://docs.cloud.google.com/compute/docs/connect/ssh-using-iap).
[CUDA 13.0 driver compatibility](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/).
[VM runtime limits](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime).

### Cross-provider parity

Bind the local source tree's pinned SmolLM3-3B revision and base file hashes,
step-510 adapter weights and loader, tokenizer files and chat template,
prompt/request digests, V3 grammar, greedy settings, FP32 precision, attention
implementation, EOS and 128-token cap. The archived GPU ran torch
`2.14.1+cu130`, transformers `4.53.0`, PEFT `0.16.0`, and tokenizers
`0.21.1`. Keep provider and driver provenance explicit alongside model identity.

Replay the four smoke identities in a fresh namespace. All previous smoke
used rendered prompt SHA-256
`d8521a927bd3beed4a7d342153838b3569547fb78f4f449ab3fad660433bc1fb`,
1,335 prompt tokens and `MODEL_EOS`. The frozen request and message digests
remain anchored to the same `smoke-input-v1.json` and work order.

| Smoke arm | Output tokens | Generation token-vector SHA-256 |
| --- | ---: | --- |
| `SMOKE-M0-native` | 61 | `623547bf46bf7d9d169ff98766430a0df504fd6f97308364e86d03973409b36e` |
| `SMOKE-M0-constrained` | 54 | `e23c86d6f45c9032093a5e1f45b70efd5e206a978c01544d6d487911b0092117` |
| `SMOKE-M1-native` | 55 | `dbdf9cbc2134976c69a37f27494cb1d3c952e040c73107c22c827efba773c9ca` |
| `SMOKE-M1-constrained` | 55 | `dbdf9cbc2134976c69a37f27494cb1d3c952e040c73107c22c827efba773c9ca` |

The old vectors include three distinct outputs across the four arms. Compare
all four new chains to the prior receipt for rendered and tokenized prompt,
generation vector, termination, parsed action and adapter state/restore
checks. The gate requires exact frozen input and runtime identity, validated
chains, all four parsed actions and token-vector equality on the selected
same-GPU candidate. Preserve and review any divergence before spending the
remaining scientific calls. Exact smoke passes only qualify those four calls.
The 96 future D1 calls would form a within-VM paired contrast at fixed provider.
D1 versus the existing Colab principal cells is a descriptive cross-provider
comparison with a possible provider-by-prompt interaction. The same caveat
applies to D5 versus historic zero-shot, and items from different VM attempts
keep separate provider/session provenance.
