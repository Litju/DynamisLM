# Research project migration

RES-933 establishes Action and Reason as project ownership boundaries. This map covers this change; paths not listed as moves remain in place.

| Old path | New path | Treatment |
| --- | --- | --- |
| `docs/research/A3-EVALUATION-RECOVERY.md` | `projects/action/A3-EVALUATION-RECOVERY.md` | Byte-identical move; relative links to root experiments remain valid. |
| `scripts/a1_principal_errors.py` | `projects/action/a1_principal_errors.py` | Implementation moved; the original module retains its public research functions and command entrypoint. |
| — | `projects/action/README.md`, `projects/reason/README.md` | Project indexes. |
| — | `projects/MIGRATION.md` | Ownership and migration record. |

## Ownership and retained paths

- Shared scientific core: `src/dynamislm/`, `registries/`, and applicable shared scientific contracts and qualification records under `docs/`.
- Action research: historical `experiments/a0/`, `a01/`, `a02/`, `a03/`, `a1/`, `a2/`, `a3/`; corresponding experiment scripts, tests and A0–A3 research documents. These include frozen protocols, manifests, scripts and source closures. For example, `scripts/res834_a3_pilot.py` reads `docs/research/A3-PREPARATION.md` directly and `scripts/res833_a2_build.py` names `docs/research/A2-PREREGISTRATION.md`. Keep historical paths and reproduce at the pinned commits.
- Reason research: `projects/reason/`; no Reason experiment implementation or result is asserted by this migration.
- Shared research utilities: `formal/` and cross-project research documentation, including `docs/research/PROGRAM.md`. Lean's formal model and finite correspondence have the distinct limits in `formal/README.md`.
- Repository tooling: `scripts/ci.sh`, `scripts/ci-shard.sh`, `scripts/test_shards.py`, `scripts/repository_policy.py`, `.github/`, `.githooks/`, `.repo-policy/`, `pyproject.toml`, `uv.lock`, `packaging/`, and shared test infrastructure. Other `scripts/` and `tests/` are classified by their corresponding experiment or scientific core.
- Historical immutable evidence: digest-pinned entries in `.repo-policy/noncode-inventory.tsv`, experiment manifests and `reports/`; retain their bytes and original paths. Private empirical source bytes and canonical rows remain outside Git.

The Python wheel still packages `src/dynamislm`; supported module invocations remain at their historical locations. Science and Unified remain roadmap tracks rather than empty project directories.
