# DynamisLM-Reason

Reason is the research project for mathematical and multistep scientific reasoning within the DynamisLM program. It shares the deterministic scientific foundation in `src/dynamislm/` and the optional Lean workspace in `formal/`; these are not duplicated here.

The research direction includes reviewed theorem tasks, fixed statements and provenance, held-out theorem families, and kernel checking of proof candidates. A proof of a formal model does not establish empirical scientific validity or correctness of the full Python implementation. See the [formal pilot and adoption boundary](../../formal/README.md#adoption-and-cost) and [program roadmap](../../docs/research/PROGRAM.md).

No Reason experiment, dataset, model result or qualification is claimed here. The roadmap's sequencing and individual mission gates govern any later experiment. Run `./scripts/ci.sh` for shared repository QA and use the commands in the formal workspace for the optional build and finite correspondence checks; neither constitutes a Reason evaluation.
