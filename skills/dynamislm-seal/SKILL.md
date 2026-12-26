---
name: dynamislm-seal
description: Verify, review, publish and hand off a finished unit of work. Use before claiming completion, pushing, opening or merging a PR, or changing a Linear status.
---

# Seal a unit of work

## Authority

- [AGENTS.md](../../AGENTS.md) and [CONTRIBUTING.md](../../CONTRIBUTING.md)
- [HOSTED_CI.md](../../docs/operations/HOSTED_CI.md) for gates, review and merge policy

## Four states that are not the same

| State | Evidence |
| --- | --- |
| Engineering ready | Tests, review and hosted CI pass |
| Experiment complete | The ledger holds a decision that replays |
| Candidate | A favourable decision, and the owner accepts it for a confirmatory study |
| Qualified | A confirmatory study and an independent human review pass |

Claim only the state that the evidence shows.

## Procedure

1. Reread the issue. List each requirement with its evidence.
2. Read the whole diff for scope, secrets and accidental files.
3. Commit. The subject starts with `RES-n: `.
4. Run `./scripts/ci-push.sh`. Changes to shared settings or test configuration need `./scripts/ci.sh`.
5. Ask an agent that did not write the change to review the exact head. Check each finding against the code, then fix it or record why not.
6. Push and complete the PR template with the current head and base.
7. Wait for hosted `ci` on that head. A new commit needs a new review of the change and a new run.
8. Merge only under the standing policy. Changes to scientific authority, thresholds, protected data, qualification or release need human review.
9. Confirm the merge, then update Linear and [PROGRAM.md](../../docs/research/PROGRAM.md).

## Verify

```bash
gh pr checks PR_NUMBER
gh pr view PR_NUMBER --json headRefOid,mergeStateStatus,reviewDecision
```

## If it fails

Red CI, an unresolved finding or missing evidence means not done. Say which one. Never bypass a hook, and never edit an expected hash or count to pass.

## Example

All tests pass for a new trainer, and no model has been trained with it. The claim is "engineering ready", and the report says that learning is untested.
