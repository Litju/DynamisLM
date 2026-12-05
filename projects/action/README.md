# DynamisLM-Action

Action studies scientific intent, action selection and tool use by compact language models. The model proposes an action; the shared deterministic Python package decides whether it is authorized. Measurement identity, provenance, comparability and claim authority remain in `src/dynamislm/`.

## Status and experiments

The A0 historical studies, A1 diagnosis, A2 synthetic corpus qualification and A3 DEV feasibility pilot are documented in the [program](../../docs/research/PROGRAM.md). In A3, a model trained on 513 examples reached 84.15% cluster-weighted strict action accuracy on 49 frozen synthetic DEV cases; the strongest M0 scored 17.07% and both retrieval controls scored 90.24%. The preregistered decision is **PAUSE**. Full A3 qualification and the DEV-OOD progression gate remain unevaluated; A4 and A5 remain gated. These results do not establish production or general scientific performance. See the [feasibility report](../../docs/research/A3-FEASIBILITY-REPORT.md) and [manuscript](../../docs/research/MANUSCRIPT.md).

Historical contracts, runners, experiments and reports remain at their original paths when their source closure or evidence uses those paths. `experiments/a0/` through `experiments/a3/`, the corresponding `scripts/a0*`, `scripts/a1*`, `scripts/res833*`, `scripts/res834*`, and A0–A3 research documents are Action-owned. The [evaluation recovery record](A3-EVALUATION-RECOVERY.md) and [A1 CPU replay implementation](a1_principal_errors.py) are maintained here; `python -m scripts.a1_principal_errors` remains the supported historical command. Historical experiments must be reproduced against their pinned commits and private inputs; do not infer permission for new model execution from reproduction instructions.

## CPU verification

From the repository root, `./scripts/ci.sh` runs local repository QA. The [formal workspace](../../formal/README.md) describes the Lean builds and finite Python correspondence checks. Experiment-specific commands, inputs, pinned commits and limitations are recorded in the [A2 data card](../../docs/research/A2-DATA-CARD.md), [A3 closeout](../../docs/research/A3-FEASIBILITY-REPORT.md), and [manuscript](../../docs/research/MANUSCRIPT.md). Private custody inputs may be required.
