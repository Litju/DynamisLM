# RES-1029 Science split correction and teacher pilot

## Disposition

- **Source split: corrected and frozen.** The family-closure rule that blocked
  the campaign is replaced prospectively. All nine domains have training,
  validation and screen support.
- **Teacher: NOT QUALIFIED.** 12 of 48 pilot examples were accepted; the
  registered gate needs 36 of 48 and 8 of 12 in every domain. The independent
  reviewer also failed its own calibration.
- **Campaign stopped at that gate.** No instruction corpus, RES-416 grant,
  student training or A/B/C evaluation exists. RES-1030 stays blocked. Science
  V1 has **NO_CANDIDATE** from this campaign, and B3 effectiveness is untested.

This continues the [recovery record](RES-1029-SCIENCE-B2-RECOVERY.md) from main
`600077e5395ae00d45751613028bf0e5ba91e156`. Its manifests, receipts, scores and
protocol are unchanged.

## What was wrong with the split

The earlier rule joined publications that shared a broad topic family, took the
transitive closure and held out the smallest component. Topic similarity was
treated as evidence dependence, so validation reduced to one nutrition study.

The revised design keeps three questions apart:

| Question | Mechanism |
| --- | --- |
| What does a source teach? | Adjudicated domains, counted only where a passage has at least two domain cues |
| Do two sources share evidence? | Lineage register of HARD, UNRESOLVED and INDEPENDENT pairs; HARD and UNRESOLVED are grouped |
| Does an example repeat a held-out problem? | Frozen concept split and exclusion screen, applied to every passage and row |

Citation, shared-author, shared-registration and shared-reference signals are
recomputed from the article bytes. An undispositioned signal fails the build.
A salted deterministic draw then chooses the smallest held-out set that meets
the coverage policy. Structural transfer is a separate slice: the 17 unseen bank
concept groups are withheld from every role.

## Frozen split

| Role | Publications | Lineage groups | Passages | Tokens |
| --- | ---: | ---: | ---: | ---: |
| Train | 28 | 23 | 798 | 156,955 |
| Validation | 6 | 6 | 145 | 32,130 |
| Screen | 11 | 6 | 242 | 41,837 |

The 37 retained publications could not meet the policy. Of 40 further CC BY or
CC0 candidates, 12 were added; removing them one at a time in a fixed order
found none that could be spared. Four of the 37 were withdrawn after
adjudication because they teach no in-scope domain. The
[inputs](../../projects/science/b2/split-v2-inputs.json),
[lineage register](../../projects/science/b2/lineage-v2.json) and
[split](../../projects/science/b2/split-v2.json) carry every decision, source
digest and output digest.

Training-load response has one group in every role: 1,503 training, 1,559
validation and 1,227 screen tokens. That is a real evidence shortage.

## Teacher pilot

Qwen3-14B (`40c069824f4251a91eefaf281ebe4c544efd3e18`, Apache-2.0) wrote 48
examples from training passages. Phi-4
(`2db69c1c3e91a05d2c64a3185acfbaf36f744e25`, MIT) reviewed them without seeing
the teacher's identity. Both ran in 4-bit on one T4. Deterministic checks covered
quotes, arithmetic, unsourced numbers, contamination and held-out concepts.
Prompts, checks and thresholds were frozen at
`0089e0e02a93c9c927cea194f816de27e15bf017` before any reply existed.

| Pilot domain | Accepted | Required |
| --- | ---: | ---: |
| Exercise physiology | 3/12 | 8 |
| Football field testing | 2/12 | 8 |
| Training load and modelling | 2/12 | 8 |
| Signal processing | 5/12 | 8 |
| **Total** | **12/48** | **36** |

An example can fail several checks:

| Failure | Examples |
| --- | ---: |
| Number with no source | 13 |
| Answer refers to a passage the reader cannot see | 12 |
| Question overlaps an exclusion | 11 |
| Support quote not in the source | 10 |
| Support quote outside 6–40 words | 10 |
| Answer overlaps an exclusion | 5 |
| Held-out concept used | 4 |
| False equation | 3 |
| Reviewer rejection | 2 |
| Copies 20 or more source words | 1 |

### Reviewer calibration

Phi-4 judged 48 matched pairs of a sound answer and the same answer with one
planted severe error. It accepted 11 of 48 severe errors; the limit was 5. It
rejected 8 of 48 sound answers, within the limit of 12. Ten of the 11 misses
were altered numerical values. In one it stated that 0.2 × 0.10 s = 0.03 s was
correct. Its acceptances therefore do not establish scientific correctness, and
the 12 accepted examples are not training material.

Phi-4 also accepted two of the three pilot examples that contained a false
equation, marking their mathematics PASS. The arithmetic check caught both.

The 24 value pairs come from the frozen benchmark bank and carry no evidence
passage. Seven of the eight rejected sound answers are of that type, so the
rejection rate may be higher than it would be with evidence.

### How much was the instrument's fault

A material part. These counts were computed after the result and change no
decision:

| Checks ignored, cumulatively | Would pass | Lowest domain |
| --- | ---: | ---: |
| None | 12/48 | 2/12 |
| Question overlap | 16/48 | 2/12 |
| Also all quote checks | 24/48 | 5/12 |
| Also references to an unseen passage | 30/48 | 6/12 |
| Also numbers with no source | 38/48 | 8/12 |

The last row would nominally reach the registered counts. **The teacher's score
therefore depends on the instrument**, and this pilot is not evidence that
Qwen3-14B cannot do the task. Known artefacts:

- The limitation prompt used the words "what evidence would be needed". That
  stock phrase matches a historical exclusion and rejected eight questions. No
  limitation example passed.
- Four examples were flagged for the unsourced number 9.81, although the
  prompt's own worked example uses it.
- Three correct derived values were flagged because they were not written as an
  equation the parser reads: 0.1225, 233.3% and 1.25.
- In five of the ten quote mismatches, every failing quote was verbatim except
  for an added full stop. The other five had small wording changes. None was
  invented.

Waiving only the 9.81 and derived-value cases gives 13 of 48, because six of
those seven examples also failed another check. Many failures are real: altered
or overlong quotes, answers that cite an unseen passage, and three false
equations.

The disqualification rests on two things: the frozen gate as registered, and the
reviewer's calibration failure, which no teacher check affects. Without a
calibrated reviewer, no acceptance count shows scientific correctness.

## Compute

| Limit | Allowed | Used |
| --- | ---: | ---: |
| Compute units | 15 | 1.59 metered (balance fell 1.47) |
| GPU minutes | 600 | 72.5 |
| Allocations | 3 | 1 |
| Purchases | 0 | 0 |

The T4 was released and the provider listed zero assignments afterwards.

## Evidence

Source text, prompts and model replies stay in the owner's evidence store.

| Artifact | SHA-256 |
| --- | --- |
| Dispatched pilot bundle | `13800eef167e0d69a0828d722d22a36a74a7b600b74899b9bdbdc6d59efe2b28` |
| Teacher replies | `73abcfe88916f19513bcba7873d088b6becbacd949c41b9069ff90cf99409270` |
| Calibration replies | `7194c97347b88447937f2a73aec63e204da0d067ab1ce4b93f0c47492b4f0647` |
| Reviews | `0bc1858df64ab07600275b4f9bd05743a0fa62ef05926ba256b2a275824c3d5b` |
| Admission decision | `a6b91783b054b35b082be3956e6a739b03e047d3df78918a6d58692bff8b2098` |

## Limits

- Lineage adjudication and scientific review were done by AI reviewers with no
  human sign-off. Independence of undetected pairs is not proven.
- Most held-out domains rest on one lineage group, so per-domain held-out
  results would be descriptive only.
- The last fixes to the equation and verdict checks, made after the second
  engineering review, were tested but not re-reviewed before the pilot ran.
- PMC10356687 (train) and PMC8950744 (screen) both draw on one 1992
  recovery-duration study. They were judged INDEPENDENT because they report
  different results from it. Joining them stays feasible but moves 19 of the 45
  sources. This must be settled before the split is used for a held-out claim.
- The 96 selected OASST1 retention prompts are prepared, not admitted.
- The worker supports a retention job; the corpus stage does not dispatch it.

### Tooling defects to fix before reuse

The code is kept as it ran. The exact-head review found these defects, none of
which changed this decision:

- `teacher_run.py` reads the pilot decision before a corpus dispatch and does not
  recompute it. The ledger does not bind that file.
- The bundle digest covers the prompts and worker, not the admission checks. The
  freeze of the checks was verified from Git history.
- The equation check compares no dimensions, reports some true percentage and
  unit equations as false, and skips some exponent forms.
- The verdict parser rejects some formatted verdict lines and can miss a
  contradictory closing verdict. All 144 pilot replies were usable
  and none contained a contradictory closing verdict.
- Dispatch, teardown and admission have no direct unit tests.

## What a later attempt would have to settle

A new attempt needs an owner decision and a fresh registration; these 48 packets
and their outcomes are exposed. It would need a reviewer that passes calibration
on altered values, or human scientific review, before any teacher is judged. It
would also need to correct the prompt and check artefacts above, and test the
checks on known-good answers first. No such run is authorized here.
