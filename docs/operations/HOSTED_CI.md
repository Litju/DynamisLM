# Hosted CI operations

One active engineering mission uses one Linear issue, one `work/res-N-description`
branch from qualified `main`, one PR and one merge decision. Same-mission review
fixes remain on that PR. Linear is scheduling authority; GitHub checks do not
prove that an issue is active. Follow [CONTRIBUTING.md](../../CONTRIBUTING.md) for
commit subjects, artifact admission and narrowly bounded automation exceptions.

## Local and hosted gates

Install hooks with `./scripts/install-hooks.sh`. Pre-commit checks staged artifact
bytes and whitespace plus Ruff; commit-msg validates the mission subject.
Pre-push rejects direct main pushes, mismatched/untested refs, non-fast-forward
updates and deletions, then runs `./scripts/ci-push.sh` on the clean committed head:
Ruff, mypy, repository policy, the shard partition and the tests related to the branch.
`scripts/related_tests.py` selects those by changed file and direct import, so it can miss
indirect effects. Shared settings such as `conftest.py`, `pyproject.toml` and `uv.lock`
select almost nothing; run `./scripts/ci.sh` for those or rely on hosted CI. Hosted `ci` runs the complete suite and is the merge gate.
Hooks are developer feedback and can be bypassed.

`./scripts/ci.sh` runs frozen uv synchronization, Ruff lint/format, mypy,
repository policy and every pytest module, and checks that QA did not mutate
tracked files. `./scripts/ci-shard.sh fast|controller|integration|campaign|scoring` runs one
hosted shard with the same checks; static checks run in the fast shard. `scripts/test_shards.py`
assigns every test module to exactly one shard and every shard re-checks that
partition. The historical invariant-to-test inventory is
[RES-541-TEST-COVERAGE.md](../../projects/action/docs/operations/RES-541-TEST-COVERAGE.md).
Stage reviewed changes before full QA: policy compares index and working bytes.
Ignored local data are never scanned or imported by these gates.

One pinned GitHub-hosted `ubuntu-24.04` workflow produces required `ci`. Its
mission-policy job and five QA shard jobs run concurrently on separate runners;
the `ci` job passes only when all six succeeded. The workflow runs on PR opening, commit synchronization, reopening, metadata editing and
ready-for-review events, plus pushes to main. Full history is fetched for exact
baseline evidence and new-commit checks. The event payload is read as data,
never interpolated into shell commands. The PR gate validates mission naming,
matching issue/branch/base/head metadata and explicit authority declarations.
Each new mission commit tree is checked, including artifacts subsequently
removed. Only new commit subjects are constrained; historical signed/provenance
ancestors are preserved. Authenticated Dependabot Actions updates receive only
the path/subject exception documented in CONTRIBUTING; they still run full QA.

The existing hosted workflow supplies deterministic evidence. Every routine
implementation, internal research tooling change, and bounded development report
requires independent adversarial agent review, applicable scientific verification,
reproducible evidence, and passing exact-head hosted CI. Record the reviewed head,
findings and dispositions, and relevant checks and evidence digests in the PR.
The reviewer must be separate from the authoring agent. Agent review is advisory
and the recorded verification supplies deterministic evidence. Recheck findings
against the actual head and resolve or explicitly disposition any remaining
findings before merging.

Independent human review is reserved for material scientific-authority changes,
changes to acceptance thresholds, protected-data custody, independent
qualification, and release decisions. Treat mixed-scope PRs under the stricter applicable
review requirement. Receipt verification, artifact admission, rights,
custody and separate compute and training authorization remain independent gates.
Use the recorded owner authorization for work inside its approved scope.
A changed workload, data scope or scientific claim requires its applicable review.

The owner granted standing authorization for routine merges meeting these
requirements and approved PR #94 as the first governed merge. A new head
requires refreshed review and CI. Verify the latest base and the reviewed PR
head before merging. Record the merge decision and reconcile the active Linear
issue after confirming the merge.

The sole historical mission exception is PR #46 in `Litju/DynamisLM`, on
`julitocrztuga/res-541-a0-wslcolab-gpu-scientific-reasoning-alpha-development-only`.
Only the 27 commits from audit baseline through pinned
`97d361badf02a80b411aaefdb6ddac1c4e8e126e` are exempt from new subject/metadata
requirements. Exact PR/repository/branch identity and pinned ancestry are checked.
Subsequent commits must use `RES-541: ` subjects, current PR metadata and current
artifact admission. Only unchanged additions at that historical head receive automatic historical
admission. This includes the public private-key-format marker in the exact pinned
issuer source; changed source bytes receive normal secret scanning. Modified/new
non-code artifacts require the inventory.
Local hooks on that branch read PR #46 via authenticated GitHub CLI and fail closed
if identity/history cannot be verified. This authorizes no experiment or merge.

## Artifact and scientific evidence policy

`.repo-policy/noncode-inventory.tsv` exhaustively lists tracked non-code files,
classifications, retention reasons and immutable evidence SHA-256 values.
It is the reviewed admission list for new Markdown, JSON and other non-code
artifacts, not a blanket research-output exception. Baseline scientific documents,
receipts, public registry metadata, qualification reports and the synthetic table
are compared against audit commit `6d6892c95134f83ffdb224e11e6e3603296fc5ed`.
Changing an inventory digest cannot authorize changing baseline evidence.
The historical RES75 decision record is retained unchanged; current operating
policy is this document and CONTRIBUTING.

No baseline file was demonstrated safe and unnecessary to delete; the exact
deletion inventory is empty. Source reports are metadata/qualification evidence,
not raw source bytes or real canonical row tables. The sole tabular fixture is
100 bytes, explicitly synthetic, allowlisted and pinned. All files are limited
to 1 MiB; notebooks, binary artifacts, datasets, weights, caches, private keys,
known token forms, symlinks and submodules are rejected. Arbitrary text cannot be
certified non-sensitive mechanically; review and data-use authority still apply.

## Main ruleset and read-back

Repository ruleset **22691929**, DynamisLM Main Authority, is active on the
default branch with no exclusions or bypass actors. Its required settings
under the approved solo-maintainer policy are below.

| Setting | Required value |
| --- | --- |
| Pull request required | Yes |
| Repository-wide approving review count | 0 |
| Last-push approval by another reviewer | Off |
| Resolve review conversations | On |
| Required check | Strict, up-to-date `ci` from GitHub Actions, integration ID `15368` |
| Force pushes | Blocked |
| Branch deletion | Blocked |
| Bypass actors | Empty |

Read back the live settings before merge. For the required `ci` run, verify
the reviewed PR head, the expected GitHub Actions producer, and successful
mission and QA jobs. Preserve the tested tree and recorded review in the merge
decision. Prefer merge commits when provenance binds commit identities.

```bash
gh api repos/Litju/DynamisLM/rulesets/22691929
gh api repos/Litju/DynamisLM/rules/branches/main
gh pr checks <PR_NUMBER>
gh run view <RUN_ID> --json jobs,headSha,status,conclusion
```

Read the live issue, open PRs, branch lineage, current-head review findings,
scientific/data boundaries and required check results for the final merge
decision. RES-541 PR #46 remains draft/parked with historical evidence unchanged;
RES-556 does not authorize A1, M0, GPU, model training, protected PSE access,
release, or a scientific authority change.
