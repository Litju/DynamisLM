# RES-967: one evidence-conditioned decision adapter

**Result: the adapter failed the registered screen. The 48-question comparison was not run, and nothing is a candidate for release or further training.**

This mission trained the single adapter proposed in [RES-965](RES-965-SCIENTIFIC-DECISIONS.md) and applied its frozen gates without changes. No reserve data were accessed.

## Screening result

Eight development questions (four pairs), one reply per system, seed 960, with a 4,096-token budget.

| Measure | Foundation (A) | Adapter (C) |
| --- | ---: | ---: |
| Fully correct | 7/8 | 3/8 |
| Correct decision with a valid reason | 7/8 | 5/8 |
| Both questions of a pair fully correct | 3/4 | 1/4 |
| Correct requested number | 8/8 | 7/8 |
| Severe scientific errors | 1 | 3 |
| Complete replies | 8/8 | 8/8 |
| Generated tokens | 4,767 | 615 |

The screen required at least four fully correct adapter replies and no severe error that the foundation did not make. The adapter had three correct replies and two new severe errors. It was fully correct on no question that the foundation missed.

## What went wrong

| Question | Adapter error |
| --- | --- |
| Reading taken at 26 °C, correction validated for 15 to 25 °C | Called 26 °C within the range and applied the correction. New severe error. |
| Three of ten players replaced | Correctly refused the within-player change, then stated without evidence that the new players raised the mean. New severe error. |
| Same ten players on both visits | Denied that the difference in means equals the mean within-player change. The foundation made the same severe error. |
| Two equal areas | Computed 150 kPa, then called its agreement with the unweighted mean a coincidence. |
| Reading taken at 25 °C | Correct value and reason, then a false statement about subtracting a negative shift. |

Replies became much shorter, and several joined correct arithmetic to a false or contradictory explanation. That pattern is consistent with learning the wording of the training answers more than the decision, but eight questions cannot establish the cause.

The failure does not depend on the borderline grades. If the replaced-players and 25 °C replies were both accepted in full, the 26 °C reply would still be a new severe error and the screen would still fail.

## Training

| Item | Value |
| --- | --- |
| TRAIN | 288 rows, SHA-256 `6b43216d25d1dba5ccab32fc015c65d6da560e1358f430529be28c16bd588290` |
| Foundation | Qwen/Qwen3-4B-Instruct-2507 at `cdbee75f17c01a7cc42f958dc650907174af0554` |
| Recipe | Fresh rank-16 QLoRA, frozen in RES-965, one epoch |
| Updates | 288 steps, 287 applied, one skipped for a non-finite gradient |
| Supervised tokens | 26,904 |
| Mean loss, first and last third | 1.98, 0.60 |
| Adapter SHA-256 | `29bb6e09ddc67bed967ad1b8a39dec346c40bee5cfc0749a776e16031b2d72d2` |

The falling loss did not carry over to correct answers on new questions.

## Resources

One Tesla T4 was allocated for 792 seconds, of a 7,800-second limit. The account balance fell from 447.92 to 447.64 compute units (0.28, of a 3.25 limit), read shortly after release. The second allocation was not used. Release was verified with zero active assignments. No compute was purchased.

## Data rights

All 288 training answers are AI-drafted: 256 by OpenAI `gpt-6.3-astra` through Codex, and 32 from generators credited to Claude Opus 5.6. An independent AI reviewer first refused admission because the evidence did not say so. The owner then accepted the use for one internal, unreleased adapter. Whether the providers' terms permit it is not determined. The temporary training grant was installed in commit `b4dbc25` and is removed in this change.

## Limitations

- Eight questions with one seed can veto this adapter. They do not measure its general ability, and the comparison that could was not reached.
- All grading and review was by AI. Each reply had one grader, and no human scientific sign-off exists.
- Blinding was partial. No system names or paired replies were shown, but both graders noticed two styles of reply, and one could see project context that suggested an adapter comparison.
- The 256 decision answers come from 36 authored explanations, so they contain little independent content.
- The screen does not test retention.

## Replay

The private evidence folder is `RES-967/`. Use a copy of its `run` directory as `ROOT`:

```bash
P=af00cc69d95a6c79192e557e398acb0e3dce43a7ba57a7ecceb98199074c06f8
uv run python -m projects.reason.decision_run evaluate selection $P --review ROOT/selection/reviews.json --root ROOT
uv run python -m projects.reason.decision_run training --root ROOT
```

| Artifact | SHA-256 |
| --- | --- |
| Run plan, source commit `b4dbc25` | `af00cc69d95a6c79192e557e398acb0e3dce43a7ba57a7ecceb98199074c06f8` |
| Checkpoint archive | `04c2bdddc883c05013aacde8b69c8299c487f8032965ed296bdf0421e9a0875c` |
| Blinded reviews | `c0131370ed448b5826027acac063f55083af51bc47f9a5b1375ea0625cd98ec4` |
