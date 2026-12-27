# RES-1029: a corpus from verified fact records

## Release 1: rejected

**The owner rejected this release on 27 December 2026, before the human audit.** No model was trained on it.

An open-weight model, Qwen3-14B, worded answers to fixed questions about verified source passages. It invented no question and saw the full passage. Every row then passed mechanical checks and a separate reviewer model, gpt-oss-20b. The run met its registered engineering rule with 197 science rows in all nine domains.

The rows were still not fit to teach from.

| Check | Result |
| --- | --- |
| Rows read by two AI readers, none of them in the audit sample | 40 |
| Marked as severe errors | 11 |
| Clearly wrong | about 12 |
| Flagged rows checked again against the passage | 9: eight wrong, one arguable |
| Limit of the registered human audit | 2 inaccurate of 48, no severe error |

No person graded a row. The AI readings are advisory. They were the reason to stop before asking a person for the audit, and the owner took the decision.

**What was wrong.** Numbers were copied correctly. The errors were in meaning:

- hypotheses and aims presented as findings
- findings called uncertain, and suggestions called results
- a statement about one group or device moved to another
- "the evidence does not report" something that it reports

The writing prompt asked the model to say what was not reported, and that produced many of the false statements of the last kind. The mechanical checks compare values, units, directions and quotations, so they saw none of this. The reviewer model accepted all of the rows named above.

## The two runs

| Charter | Decision | Allocation | Charged |
| --- | --- | --- | ---: |
| `fb10425beb1b845699987544844fda1a6ec6ba19098e5347e9ef10336601b256` | `VETOED` at the pilot, 16 of 18 | 1 of 3 | 0.399 CU, 1,088 s |
| `656e8d1810c0c0399e488d132889f5e7e3f178276d04f947200bc7957694f602` | `ENGINEERING_READY`, 197 rows | 2 of 3 | 1.740 CU, 4,745 s |

The first run stopped because of a defect in the controller. Its time margin left 11 of 27 reviews unsent, and the gate counted them as rejections. All 16 reviewed rows were accepted. The second charter says that it repeats the first, with the same rows, prompts, checks and threshold.

Both decisions replay from the retained bytes at the commit that each charter binds: `508ab5d` for the first and `8a2fc41` for the second.
