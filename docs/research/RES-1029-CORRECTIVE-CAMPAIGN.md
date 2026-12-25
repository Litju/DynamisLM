# RES-1029 Science V1 corrective campaign

## Disposition

- **Reviewer: qualified, at the limit.** gpt-oss-20b accepted 5 of 48 severe errors
  (limit 5) and rejected 1 of 48 sound answers (limit 12).
- **Teacher: NOT QUALIFIED.** 27 of 48 pilot examples were accepted. The registered
  gate needs 36, and 8 of 12 in every domain. Only signal processing reached 8.
- **Campaign stopped at that gate.** No corpus, training grant, student training or
  A/B/C evaluation exists.
- **Science V1: INCOMPLETE.** A scientific prerequisite failed, so adaptation was
  never compared with the foundation. There is no candidate to advance to Reason V2.
  The first pilot stopped at the same gate and was recorded as NO_CANDIDATE. This
  record reads that label as needing a trained candidate that failed; none was trained.

This follows the [first pilot](RES-1029-SCIENCE-SPLIT-AND-TEACHER-PILOT.md), whose
score (12 of 48) and failed Phi-4 calibration are unchanged. The two pilots differ in
prompts, checks, runtime and reviewer, so 12 and 27 are not a measured improvement.

## What was corrected before the run

| Problem in the first pilot | Correction |
| --- | --- |
| PMC10356687 (train) and PMC8950744 (screen) both report Balsom et al. 1992 | Joined; [split v3](../../projects/science/b2/split-v3.json) and [register v3](../../projects/science/b2/lineage-v3.json) refrozen with all nine domains in every role |
| The teacher had to copy quotes exactly | Supporting sentences are extracted; provenance stays outside the conversation |
| Questions about a result hid the evidence | Interpretation, limitation and partial-answer questions show the passage |
| Equations were compared as bare numbers | [Values and dimensions](../../projects/science/quantities.py) are both checked, including chains, percentages, exponents and unit conversions |
| 9.81 and derived values had "no source" | Every number is classed as supplied, sourced, constant, derived, supposed or unsupported |
| Stock phrases and unit spellings counted as contamination | A lexical match must share eight words, four with content; held-out concepts are still refused |
| Decisions and checks were not bound to the run | One plan digest binds every bundle, prompt, check, threshold and control; each gate replays and is named in the ledger |

The checker found `75 kg * 6.5 m/s = 487.5 N` in the first pilot's replies. The earlier
checker had passed it.

Split v3 has 31 training, 7 validation and 7 screen publications. Training-load
response still has one lineage group in each role.

An independent review of the exact commit blocked the dispatch twice. It found a stage
order that would have skipped both gates, a library path that would have hidden the
GPU, and a parser crash. All were fixed before the plan was frozen at `9a1b3c5`.

## Reviewer calibration

gpt-oss-20b was chosen once, before any output: Apache-2.0, a different developer and
architecture from the teacher, trained in the 4-bit format it was served in, and small
enough for a T4. No other reviewer was tried.

The [48 control pairs](../../projects/science/b2/controls-v3.json) use articles outside
every split role. One planted passage separates each severe answer from its sound twin.
Two agents who had not written them labelled all 96 correctly without seeing the key.

All 96 replies were readable and none contradicted itself. The five accepted errors
were real misses in study design, comparability, interpretation and uncertainty: a fixed treatment
order, tuning and scoring on the same athletes, times from different protocols used as
one norm, a non-significant result read as equivalence, and heart-rate load used to
clear a second sprint day. Two further severe errors were rejected but not marked
severe; the registered rule counts them as caught.

## Pilot result

Qwen3-14B wrote 48 fresh examples from windows the first pilot never used. All 48
replies were complete and in the right format.

| Domain | Accepted | Required |
| --- | ---: | ---: |
| Exercise physiology | 6/12 | 8 |
| Football field testing | 6/12 | 8 |
| Training load and modelling | 7/12 | 8 |
| Signal processing | 8/12 | 8 |
| **Total** | **27/48** | **36** |

| Question kind | Accepted |
| --- | ---: |
| Evidence shown (interpretation, limitation, partial answer) | 17/20 |
| Evidence hidden (concept, mechanism, method, calculation) | 10/28 |

An example can fail several checks:

| Failure | Examples | Type |
| --- | ---: | --- |
| Answer cites a passage or study the reader never sees | 14 | Format |
| Reviewer rejection, all marked severe | 12 | Scientific |
| Held-out concept named | 3 | Contamination |
| Number with no origin | 2 | Scientific |
| False equation | 1 | Scientific |
| Copies 20 or more source words | 1 | Format |

Of the 21 rejected examples, 13 had a scientific failure, 6 only a format failure, 1
only contamination, and 1 contamination and format. The reviewer's reasons include
invented cut-off frequencies and lactate values, and results claimed from a passage that
only described methods.

At least one severe rejection is probably wrong. The reviewer called an inverse
association between running economy and maximal oxygen uptake a sign error, but the
passage states it. Another rejection rests on an illustrative 0.3 introduced by "such
as". Reversing both gives 29 of 48, with football at 6 and exercise physiology at 7, so
the gate still fails.

### Does the result depend on the checks?

The count does. These figures were computed after the result and change no decision:

| Rule | Would pass | Lowest domain |
| --- | ---: | ---: |
| As registered | 27/48 | 6/12 |
| Format failures ignored | 33/48 | 7/12 |
| Format and contamination ignored | 35/48 | 7/12 |
| Reviewer alone, no other check | 36/48 | 8/12 |

The last row would nominally meet the gate, so the reviewer's verdicts alone do not
show that the teacher failed. A second reading does suggest it.

### Second reading

A separate AI reviewer read all 48 answers without seeing any verdict. It was not
calibrated on the controls, so its count is advisory.

| | Second reading accepts | Second reading rejects |
| --- | ---: | ---: |
| Admitted by the campaign | 14 | 13 |
| Rejected by the campaign | 6 | 15 |

It accepted 20 of 48, and rejected 19 of the 36 answers that gpt-oss-20b accepted. Of its
13 rejections among admitted examples, 3 were high, 7 medium and 3 low confidence. These errors in **admitted** examples were confirmed against the
source passage:

- Tolerable exercise durations of 304 to 847 seconds became joules of work.
- A knee-extension experiment was described as cycling.
- A sprint-time change above the equivalence range was called beneficial. Longer times
  are worse, and the passage says so.
- Limits of agreement of -10 to 7 ms were given as -10 to 10 ms.

The 27 admitted examples are therefore not training material.

## What this shows

- With this prompt, runtime and set of passages, Qwen3-14B does not write science
  examples reliably enough to teach from. In the second reading, 19 of 28 rejections were
  for misreported or invented evidence. Arithmetic was rarely the problem: one of 48
  answers had a false equation.
- Hiding the evidence is a large part of the difficulty: 10 of 28 against 17 of 20. The
  question kinds differ too, so this is an association.
- It does not show that every open-weight teacher fails, or that a science-adapted
  student would not improve. Neither was tested.

## Compute

| Limit | Allowed | This run | Campaign total |
| --- | ---: | ---: | ---: |
| Compute units | 15 | 1.27 metered (balance fell 1.05) | 2.86 |
| GPU minutes | 600 | 57.5 | 130.0 |
| Allocations | 3 | 1 | 2 |
| Purchases | 0 | 0 | 0 |

The T4 was released when the gate closed. The provider listed no assignment, and a
later check showed an idle account with 444.53 units. The third allocation was not used.

## Evidence

Source text, prompts, controls and replies stay in the owner's evidence store, apart
from the one equation quoted above.

| Artifact | SHA-256 |
| --- | --- |
| Plan | `eff933846868260c43ee0d5af81f8a5acc325b9662de820c475cf810947799f2` |
| Calibration replies | `bccc638ae006334d95d8d60386878596b65ab8a19b1abb07ef9394ebc48efc04` |
| Calibration decision | `7b1e5b7647b917c8d8ce5138ced87ff9e3e87c69454033803ae401d7ac544a52` |
| Teacher replies | `11f55efa05538b7e5a82f70d5ae904d7bea619a654a01bf2fb43a42454596305` |
| Reviews | `283843cf4ce60766023a38b12530b7e1c85241db20b90971d7f78499e4f6d97a` |
| Pilot decision | `2c253eeae5f404fa2885d99fbb4a59c1b0b5013e7447be208dbbc47efcf4ed58` |
| Second reading, input | `9cabbeb201d14cb4a08d9db4b8579cc117cb820e62e9c59a0e1723ba11ffb96d` |
| Second reading, verdicts | `3c396cdb955d5d3327baeecedfb388e28ae52efec924ae2d14e8ab849ac7ae96` |
| Ledger | `ba339f565c2a7c249a309f85cdea19802c1bf12b47503474febaf68c85531c04` |

`python -m projects.science.teacher_run replay` recomputes both decisions from the
retained bytes at commit `9a1b3c5`.

## Limits

- All review was done by AI. No human checked a control, an answer or a verdict.
- Claude agents wrote the controls and the second reading. Neither enters any corpus.
- The reviewer passed at its limit. The second reading suggests it misses misreported
  evidence more often than planted errors, which the controls did not isolate.
- Control answers are shorter than teacher answers (about 190 words against a median of
  240).
- The number check compares values, not units, and trusts any number in the teacher's own
  question. Two of the confirmed errors, the joules and the -10 to 10 ms, entered through
  the question and were classed as supplied.
- The label-check verdicts and key are in the evidence store. The pre-dispatch review
  reports were not retained as files; the resulting fixes are in the commit history.
- The teacher's 4-bit file and runtime differ from the first pilot. This was decided
  before the run and is not tested separately.

## Recommendation

1. **Science V1:** keep the untouched foundation. Do not train on these examples.
2. **Reason V2:** do not start it on the assumption that Science adaptation helped or
   failed. If the owner wants it, it should start from the untouched foundation.
3. **A further Science attempt** needs a new owner decision and a different source of
   supervision, such as human-written or human-checked examples, or a stronger teacher
   whose licence permits training. It should show the evidence, compare every value in the
   question and the answer with its unit and source sentence, and calibrate the reviewer
   on misreported evidence. Repeating this teacher with another prompt is not recommended.
4. **Evidence retrieval** is the measured alternative and needs no training, but its effect
   is small. In [B1](RES-1028-SCIENCE-B1.md) evidence moved the foundation from 14 to 19 of
   38 items (8 gained, 3 lost). Without the near-verbatim groups it moved from 14 to 16 of
   30. Of the 38 evidence answers, 9 still had an agreed severe error.
