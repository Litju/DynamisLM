# RES-1048: repairs, Research Harness V2 and skills

**Result: 13 of the 14 repairs are fixed and tested. One small archive question needs the owner. The shared research harness and 14 agent skills are in place, and the next Science comparison runs from registered operations to a replayed decision on a CPU.**

This is engineering readiness. No model was loaded with real weights, trained or evaluated, and no GPU was allocated. Whether the repaired method teaches Qwen3-4B anything is still unknown.

## What is ready and what is not

| Question | Answer |
| --- | --- |
| Can bad numbers, units, signs or copied words enter the training rows? | The known failures are rejected, and corrupted copies of valid rows fail. The checks know explicit wordings and do not understand a paragraph, so a human audit is still required. |
| Is there a corpus? | No. There is enough verified material to build one. |
| Do the training mechanics work? | Yes on a CPU, with a pure-Python model and with a tiny random Qwen3. The 4-bit path on a T4 is untested. |
| Is there a calibrated judge? | No. The new controls exist, and no judge has taken them. |
| Can the comparison run? | The rehearsal runs with scripted replies. A real run needs a corpus, a human audit, a training grant and a GPU authorization. |

## Repairs

[`repair-disposition.json`](repair-disposition.json) links each repair to its code, its tests and what remains.

| Repair | Before | After |
| --- | --- | --- |
| F-01, F-02 numbers and units | `304 s` became `304 J`, and a constant switched off the unit check | Sign, unit, dimension and source must all match |
| F-03 extraction | Formulas, tables and lists were dropped | 139 inline-math paragraphs, 17 formulas, 128 tables and 12 lists recovered from 45 publications |
| F-04, F-05, F-11 supervision | A teacher invented questions, and shared words counted as support | Rows start from quotations or registered computations. Each is verified independently |
| F-06 training | Overflowing updates were skipped, and seeds depended on batches | Every update is applied once. Resuming reproduces an uninterrupted run |
| F-07 judges | A judge that missed every severe error could pass | The same judge fails |
| F-08 benchmark units | 24 of 29 numeric items ignored the unit | All 29 check it, in a separate module |
| F-09 checkpoint screen | A teacher wrote it, and loss decided | Python grades registered problems. The screen can only reject |
| F-10 comparison | The adapted model was never tested with evidence | Both arms answer the same prompts, with and without evidence |
| F-12 training grants | Each grant needed edits to Action tests | None |
| F-13 plan binding | 28 listed files, whether or not they ran | What the worker, controller and scorers import, the scientific package and the reference answers |
| F-14 records | Reported as stale | RES-946, RES-948 and RES-949 already carry owner pause notes |

### Defects found while finishing the work

- The first Phase A commit edited `benchmark.py`, whose bytes the sealed B1 plan binds, so the B1 replay no longer verified. The new check now lives in `endpoints.py`, the sealed files are byte-identical to `main`, and a test pins their identity. All 158 B1 replies replay.
- The new number check read a Markdown list marker as a minus sign, rejected valid ratios and could not read Qwen's LaTeX. It would have failed correct answers.
- Repository codes such as `RES-70` appeared in lesson text. They are now removed and rejected.
- One engine fixture described a player covering a few metres in 45 minutes. It is refused, and match-scale inputs replace it.
- Engine rows with the same wording and different numbers could sit in different splits. A problem type now belongs to one role.

### Defects found by independent review

An agent that did not write the change reviewed commit `aa890a2` and reproduced six blocking defects. Five are fixed. The second is fixed for explicit wordings, and a paraphrase can still pass, which is why the human audit is required. Each has a regression test. Three further passes, on commits `64b7c74`, `6fc2ba8` and `18fc489`, found no blocker. They found nine smaller defects, mostly wordings that these checks accepted or rejected wrongly. The reported cases are fixed and pinned as tests. Other wordings can still be misread.

- **The analysis could change after the results.** Clusters, limits and reference answers are now checked against the charter, and a decision is computed or replayed only by the code the charter binds. Replay an old study from its own commit.
- **A correct number could hide a wrong answer.** An answer could swap baseline and follow-up, deny the right value, reverse a direction or a p-value bound, or say "caused". These are now rejected. Source records must also match a fresh extraction of their XML.
- **A gate that crashed was skipped on resume.** Its verdict is now recorded, and a missing one runs first.
- **An uncalibrated judge could supply the grades**, and a duplicate could replace a severe one. Both are refused.
- **A billed runtime could open without authorization.** It now needs a GPU stage and the owner's recorded limits.
- **The two arms ran at different precision.** Preparing the model for training raised some layers to float32. The adapted arm now loads like the base arm, and a zero adapter reproduces it exactly in the CPU test.

The review also led to a stricter checkpoint screen, a final-answer check, adapter transfer in parts without optimizer state, budget room for start-up and teardown, and charges that later evidence cannot lower.

## Measured supply

Split v3 has 31 training, 7 validation and 7 screening publications. These counts pass every mechanical check and the exclusion screen.

| Role | Fact records | With quantities | Lineage groups |
| --- | ---: | ---: | ---: |
| Train | 505 | 204 | 20 |
| Validation | 134 | 45 | 7 |
| Screen | 135 | 55 | 7 |

Training records per domain range from 22 (statistics) to 92 (biomechanics). Twenty lineage groups are the independent units, not 505 records. The registered engine adds 22 problem types, which use 4 of the 81 implemented operations.

**The rendered answers are not training targets yet.** Engine answers have a median of 78 tokens. The untouched foundation answers at a median of about 720. Training on answers this short would repeat the shortening seen in RES-957 and RES-967. They need complete native wording that passes the same verification.

## Sealed B1, checked again

The strict check was run beside the historical one on the sealed B1 replies. Nothing was rescored.

| Condition | Items | Historical numeric pass | Strict numeric pass |
| --- | ---: | ---: | ---: |
| Closed book | 29 | 23 | 21 |
| With evidence | 14 | 12 | 12 |

Two replies lose the point because they give no recognized unit for a value that the bank defines with one.

Both decisions of the corrective teacher pilot also reproduce with the current code. Their full replay stays pinned to commit `9a1b3c5`, because that plan binds its own source files.

## Research Harness V2

[`projects/harness`](../../../projects/harness) belongs to no track. The transport, watchdog, decoder and ledger format are the ones earlier campaigns used, and those campaigns' files are unchanged.

| Part | What it guarantees |
| --- | --- |
| Charter | Hypothesis, arms, data and rights, code digests, budget and decision rules are frozen first. A shared lineage between training and another role is refused. |
| Ledger | An attempt is recorded before it starts. Interrupted and failed attempts stay. Old ledgers open unchanged. |
| Runner | A stage is complete only when its outputs match the worker's own receipt. Exit code 0 is not enough. |
| Runtimes | The CPU and Colab share one interface. An unverified teardown leaves the watchdog armed, charges the whole hold and blocks the next allocation. |
| Statistics | Intervals resample whole clusters. Fewer than five clusters give no interval. |
| Decision | Ordered rules. A missing number ends as inconclusive, and a loss cannot support a favourable result. |

```bash
uv run python -m projects.harness template
uv run python -m projects.harness check draft.json
uv run python -m projects.harness status RUN_DIRECTORY
```

The Colab adapter was tested against a simulated provider. It has not allocated a real GPU.

### Failure scenarios tested

| Scenario | Outcome |
| --- | --- |
| Wrong number, unit or sign, swapped occasions, reversed direction or a causal claim, in the checked wordings | Row rejected |
| Training lineage inside the screen or another role | Charter or screen refused |
| Loss falls while answers degrade | `VETOED` |
| Judge fails calibration | `INCONCLUSIVE` |
| Empty, altered or missing model output | Stage `INVALID` |
| Colab bootstrap fails and reports success | Not completed, time charged |
| Controller dies, then resumes | Attempt closed as `INTERRUPTED`, partial files kept |
| Budget used up, or teardown unverified | No new allocation |
| Stale, broken or foreign skill copy | Named by `doctor` |

## Agent skills

All nine skills were rewritten against the current authority, and five were added: research design, supervision, model training, experiment execution and research audit. [`skills/`](../../../skills/README.md) is the only source.

| Client | Discovery | Evidence |
| --- | --- | --- |
| Claude Code 2.1.358 | Local links | A new session listed all 14 |
| Codex 0.180.0 | Local links | `codex debug prompt-input` listed all 14 |
| Carbon (`agy` 1.6.4) | Tracked pointer | Documented in the installed client. The live check hit its quota limit |
| Gemini CLI | Printed by `scripts/skills.py show` | Not installed, so not checked |

## Corrections to the proposed protocol

[NEXT-EXPERIMENT-PROTOCOL.md](NEXT-EXPERIMENT-PROTOCOL.md) is a proposal. Where it differs, these points hold.

- Split v3 has no test role. Validation is not renamed to create one.
- B1 replies are a historical reference, not an arm. Both arms are generated fresh in one campaign.
- The counts of 180 records, 960 rows and four views per record were assumptions. Use the measured supply.
- Rank 32, accumulation 16 and the length ratio are choices to test. None is an established cause of an earlier failure.
- RES-1030's gate stays: a net gain of at least 8 in 96 with a positive lower bound over concept groups, and no new severe error. The charter cannot lower it.

## Follow-up after the merge

A review of the merged code found three defects in how the comparison is decided. They are fixed, with regression tests in `tests/test_res1048_evaluation.py`. No earlier result was regraded.

| Defect | Before | After |
| --- | --- | --- |
| Severity | An uncertain foundation reply counted as severe, so a confirmed new error of the student could disappear | Severity is clear, unresolved or severe. An open pair blocks a favourable result. `open_severity` lists the replies a person must settle before the single conclusion |
| Human anchor | A favourable result was possible with no human grades, or with grades that contradicted it | The human-anchored gain must reach the registered 8 in 96 with a lower bound above zero. The charter draws the replies to grade. Judges alone give a `preliminary_gain`, which decides nothing |
| Registered numbers | The signed, unit-aware check existed and the main grading did not call it | It runs on every numeric question in both arms. It can reject a reply that both judges accepted, and never the reverse |

One change is a deliberate shift in meaning. A severe mark from one judge out of two used to end the study as `HARM`. It is now unresolved, which also blocks a favourable result, and becomes `HARM` if a person confirms it.

An independent AI review of the first version reproduced four more ways to a wrong favourable result, all through the human review: a person who could not tell was read as "clear", a person who denied the foundation's error still let it excuse the student, a human gain under 8 in 96 passed, and one person's contradictory records were accepted. All four are fixed and pinned as tests. Where a person and unanimous judges disagree, the reading that is worse for the student stands. The review also found a planted "error" that was a correct answer, control ids that gave the calibration away, and a control count that could only fail after the compute was spent.

Judges now also face wrong events, contradictory conclusions, unsupported causes, invalid comparisons and false certainty, and they fail if they call sound answers severe.

## Next steps

1. **RES-1029:** give the verified records complete native answers, verify them, and have a human scientist audit a random sample. Wording by a model needs a GPU authorization, unless a person writes it.
2. **Judges:** choose two judges, calibrate them on fresh controls, and collect human grades for a random set of replies.
3. **RES-1030:** freeze the charter on the real corpus, obtain the training grant for its exact bytes, and ask the owner to authorize the measured budget. No earlier leftover budget applies.

## Limits

- Mechanics were tested on CPU. Memory, speed and numerical behaviour of 4-bit training on a T4 were not.
- Passing a rank-32 adapter between stages on Colab moves about 264 MB, in 32 MB parts. Its cost is not measured. A training stage that is interrupted starts again.
- Lineage lists cannot show that a training text overlaps a benchmark question. The exclusion screen and the held-out concept cues do that.
- Some planted reversals are mild errors. Read a control set once before using it.
- Direction, cause and refusal checks know short lists of wordings. A paraphrase outside the list can pass, and an unusual sound answer can fail.
- The agent that implemented these repairs is an AI, and so is the independent reviewer.
