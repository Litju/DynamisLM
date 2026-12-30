# DynamisLM-Action

Action studies scientific intent, action selection and tool use by compact language models. The model proposes an action; the shared deterministic Python package decides whether it is authorized. Measurement identity, provenance, comparability and claim authority remain in `src/dynamislm/`.

## Status and experiments

The A0 historical studies, A1 diagnosis, A2 synthetic corpus qualification and A3 DEV feasibility pilot are documented in the [program](../../docs/research/PROGRAM.md). In A3, a model trained on 513 examples reached 84.15% cluster-weighted strict action accuracy on 49 frozen synthetic DEV cases; the strongest M0 scored 17.07% and both retrieval controls scored 90.24%. The preregistered decision is **PAUSE**. Full A3 qualification and the DEV-OOD progression gate remain unevaluated; A4 and A5 were not performed and are superseded. Action is now one capability of the [integrated model](../../docs/research/PROGRAM.md#one-integrated-model). These results do not establish production or general scientific performance. See the [feasibility report](docs/A3-FEASIBILITY-REPORT.md) and [manuscript](docs/MANUSCRIPT.md).

Action contracts, training, inference, evaluation and operational code live in their named subdirectories. The frozen A0–A3 inputs are under `experiments/`, with reports and historical research documents in `reports/` and `docs/`. Their original contents can name historical paths; reproduce historical results using the pinned commits and private inputs, not the current tree. The A2 V4 source closure is pinned to commit `4e6eb74e2a47e1fce867bfba9725768c37704212`; current relocated code is not that historical source. The C0 decoder file retains its historical blob, while its relocated contract dependency and checkout are a new source identity; the file check does not requalify that full dependency closure. The original `python -m scripts.a1_principal_errors` entrypoint remains available. See the [migration map](../MIGRATION.md).

The relocated A0.2 source-bound scorer, A2 V4 builder and historical native-cache and successor compatibility gates refuse to issue the old source-closure qualification from this tree. Use the original A0.2 commit `2dc66c565e918936d3be06a9302f02c4da0220aa`, A2 commit `4e6eb74e2a47e1fce867bfba9725768c37704212`, the native-cache pre-migration commit `51069b5d0a02dd72b19666fd8abeb4f04325dd62`, or the successor-compatibility commit `2ecc8e5a4d3f002bb00e15cdf51a62abf8ee76b1` as appropriate. These refusals do not change the historical results or authorize new experiments.

## Private campaign state

The ignored historical `experiments/a1/.campaign/`, `.runs/`, `.runs-v2/` and `.rehearsal/` directories were not moved. Their retained private ledgers and generations remain in their original worktrees. The relocated paths do not imply that prior campaign history or allocation has disappeared. A later separately authorized campaign must reconcile that history before any allocation; the earlier continuation allowance is exhausted and existing v2 authorization binds the original source commit.

## CPU verification

From the repository root, `./scripts/ci.sh` runs local repository QA. The [formal workspace](../../formal/README.md) describes the Lean builds and finite Python correspondence checks. Experiment-specific commands, inputs, pinned commits and limitations are recorded in the [A2 data card](docs/A2-DATA-CARD.md), [A3 closeout](docs/A3-FEASIBILITY-REPORT.md), and [manuscript](docs/MANUSCRIPT.md). Private custody inputs may be required.
