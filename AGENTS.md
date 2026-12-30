# DynamisLM agent contract

DynamisLM studies how compact language models learn scientific reasoning in football performance science. Most work is research: a question, a frozen comparison, evidence and a decision. The software exists to make that evidence trustworthy.

## Where authority lives

| Question | Source |
| --- | --- |
| What to work on now | The active Linear issue |
| Program sequence and closed results | [PROGRAM.md](docs/research/PROGRAM.md) |
| Scientific scope and claims | [Constitution V2](docs/architecture/SCIENTIFIC_CONSTITUTION_V2.md) |
| Numbers, units and operations | Registered deterministic Python in `src/dynamislm` |
| Training data | [RES-416 and RES-417 admission](docs/operations/TRAINING_ADMISSION.md) |
| Review, CI and merge | [HOSTED_CI.md](docs/operations/HOSTED_CI.md) and [CONTRIBUTING.md](CONTRIBUTING.md) |

V1 architecture and P1 documents are history. If two sources disagree, follow the one in this table and report the conflict.

## Program

- Develop one integrated model. Science, Reason, Action and Decision are capabilities that it learns jointly and that are evaluated separately. Do not start a separate checkpoint program for one of them, and do not make one a prerequisite for another.
- The former Action, Science, Reason and Unified tracks are history. Keep their results, data and code. Do not take next steps from their documents.
- The untouched `Qwen/Qwen3-4B-Instruct-2507` is the foundation and control until the owner accepts another.
- Keep exploratory development, candidate selection and independent qualification apart, as [PROGRAM.md](docs/research/PROGRAM.md#three-stages-of-evidence) defines them.

## Mission isolation

- Work only on the active Linear mission.
- One mission uses one branch and one PR.
- Do not mix unrelated cleanup or feature work into a mission PR.
- Review fixes for the same mission remain on its PR.

## Deterministic-first

- Everything mechanically derivable must be derived mechanically.
- Never replace deterministic verification with an AI assertion.
- Never change expected hashes, counts, outputs, or fixtures merely to obtain PASS.

## Scientific authority

- Scientific identities, formulas, units, thresholds, sign conventions, population scope, provenance, and comparability are authority-bearing.
- Fail closed when evidence is insufficient.
- Never broaden scientific claims silently.
- Provider-derived values must not become direct measurements by relabelling.

## Data

- Real empirical source bytes and real canonical rows remain outside Git unless an explicit mission authorizes otherwise.
- Synthetic fixtures must remain clearly synthetic and policy compliant.
- Experiment evidence, corpora and weights stay outside every worktree.
- A split separates lineages. Do not rename a role to create a test set.

## Serialization

- Serialization V3 and historical hashes remain stable unless a mission explicitly authorizes a change.
- Add a new version beside code that sealed results replay through. Do not edit it.

## Research workflow

Each study has three records: one charter, one ledger and one decision. [`projects/harness`](projects/harness) provides them for every study.

1. **Charter.** Freeze the hypothesis, arms, controls, data and rights, code digests, budget and decision rules before any result exists.
2. **Rehearsal.** Run the whole study on a CPU with synthetic inputs.
3. **Execution.** Clear each blocker that `python -m projects.harness check` names, then run. Failed and interrupted attempts stay in the ledger.
4. **Decision.** Apply the frozen rules once, then replay them from the retained bytes.

Do not add another approval step, tracker or ledger to a study. Finish everything that needs no authorization, and ask once for what does.

Keep these results apart. Each needs its own evidence.

- **Engineering ready:** the software works. It says nothing about learning.
- **Experiment complete:** a decision is recorded and replays. It may be negative.
- **Candidate:** a favourable development result that the owner accepts for a confirmatory study.
- **Qualified:** a confirmatory study and an independent human review support it.

A lower loss, a passing format check, green CI or an AI review is not evidence of scientific ability.

## Model work

- Dataset ingestion does not authorize model training.
- No GPU or model-training work without an explicit mission or gate.
- Unused budget from another study is not authorization. Never purchase compute.
- Training real weights needs a live grant for the exact bytes and a human audit of the corpus.

## QA

- Run deterministic local QA before push: `./scripts/ci-push.sh`, or `./scripts/ci.sh` when shared settings change.
- Tests should attempt to falsify contracts, including adversarial negative cases.
- Hosted CI is independent merge evidence.

## Review

- AI review is advisory reasoning, not deterministic authority.
- Verify review findings against the current head before changing code.
- Resolve or explicitly disposition blocking findings.
- Scientific, data, measurement, population, provenance, and comparability missions require final adversarial or scientific review before merge.

## Skills

Task procedures live in [`skills/`](skills/README.md), which says when to use each one. Load the matching skill before you start. In a new worktree, run `uv run python scripts/skills.py install` for Claude Code and Codex, and `doctor` if a skill looks missing or out of date. Any client can read one with `uv run python scripts/skills.py show NAME`.
