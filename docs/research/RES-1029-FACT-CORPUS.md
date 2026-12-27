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

## Release 2: superseded before the audit

Release 2 (`edbae21a1a2146d3229957d99f3faefbb84aba0ab9788f054db9c5aa80ac12b1`) quoted its sources word for word. It was not admitted, and no model was trained on it.

Measured with the pinned tokenizer, 72.0% of its supervised tokens were general replies, 24.9% classified statements and 3.1% were computations. It would have taught little about the domain. It also had these defects:

- one passage counts 24 reliable variables and lists 23
- distance per minute was called "the average distance", in 18 near-identical rows
- the classification question asked for all statements, and the answer gave examples
- the answer about two jumps of unknown origin did not separate the recorded difference from a change in the player
- general replies held facts that nobody had checked, and some were wrong

## Release 3

Release 3.1 is the current one. Training bytes: SHA-256 `5b339096e4bad1ff83f856c5e059a9867e1be2d787de88412c3ec7225d4aa6dd`. `corpus_release` builds them, and two builds gave the same bytes. The release waits for the human audit.

| Part | Source of the answer | Rows | Supervised tokens | Share |
| --- | --- | ---: | ---: | ---: |
| `problem` | 13 kinds of calculation from nine registered operations, distance per minute, and declined questions | 80 | 7,617 | 37.9% |
| `sort`, `check` | the verified sentences of release 2 | 132 | 8,000 | 39.8% |
| `uncertainty` | results with a p value or an interval | 12 | 1,733 | 8.6% |
| `knowledge` | general statements of the articles | 10 | 356 | 1.8% |
| `method` | how a quantity was calculated or defined | 10 | 340 | 1.7% |
| `limits` | limitations that the authors state | 4 | 284 | 1.4% |
| `general` | the foundation's own replies to requests for writing | 5 | 1,758 | 8.8% |
| All | | 253 | 20,088 | |

An AI reader, separate from the author, read all 255 science rows of the last build but one and recomputed the 70 numeric problems. It found no severe error, no wrong label and no wrong number. One clause about the sprint decrement was wrong in five rows and is gone. This reading is advisory.

**Release 3 and 3.1.** Release 3 (`211128320734045bd168ccf57f237aa617d797e526037939cf52126aff610d03`) was not admitted. An advisory reading of its audit sample found three wordings that went beyond their numbers, in 15 rows. Release 3.1 replaces only those. All inputs and results are the same, and the other 238 rows are byte-identical.

- Sprint decrement: the total time is longer than an ideal total based on the best sprint. It is no measure of slowing over time.
- Flight height: it is overestimated if the centre of mass is lower at first contact than at takeoff. Bent legs alone do not decide that.
- Change-of-direction deficit: a difference between two comparable measured times. It does not isolate the cost of the turn.

The exclusion screen rejected one replacement sentence about flight height because it came close to a benchmark answer key. That sentence is left out.

- **Balance.** Classification holds at most 40% of supervised tokens. Articles take turns for the places. The full verified set is published beside the training file as `extractive.jsonl`.
- **Wording.** Connecting phrases come from a pinned Apache-2.0 model, word for word. `used` names the ones in use, and `cut` and `drop` remove what is wrong.
- **Passage shown.** Every row that rests on an article shows its passage. A first build asked general statements without it. An independent AI reader found that about 10 of 24 lost their meaning, and no wording rule can settle that.
- **Left out on purpose.** Absolute change and the spread of trials belong to the checkpoint screen. Topics of the 17 unseen benchmark groups stay excluded.

**Known limits.** The only rows without a passage are registered problems and general replies. The closed-book benchmark is therefore matched by calculation and refusal rows, and not by general domain knowledge. The articles state little that is general, complete and free of its context. The audit sample leaves out the general replies.
