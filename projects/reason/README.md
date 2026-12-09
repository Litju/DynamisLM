# DynamisLM-Reason

Reason is the research project for mathematical and multistep scientific reasoning within the DynamisLM program. It shares the deterministic scientific foundation in `src/dynamislm/` and the optional Lean workspace in `formal/`; these are not duplicated here.

The research direction includes reviewed theorem tasks, fixed statements and provenance, held-out theorem families, and kernel checking of proof candidates. A proof of a formal model does not establish empirical scientific validity or correctness of the full Python implementation. See the [formal pilot and adoption boundary](../../formal/README.md#adoption-and-cost) and [program roadmap](../../docs/research/PROGRAM.md).

No Reason experiment, dataset, model result or qualification is claimed here. The roadmap's sequencing and individual mission gates govern any later experiment. Run `./scripts/ci.sh` for shared repository QA and use the commands in the formal workspace for the optional build and finite correspondence checks; neither constitutes a Reason evaluation.

## Reason V1 contracts

`contracts.py` defines the versioned task and worked-solution records.
Scientific observations retain their existing identity, result, and provenance.
A case can also bind a numeric quantity or declare a symbol with a unit. Its
premises, evidence, allowed operations, and requested claims are case-owned.
Solutions reference those bindings and declare the dependencies of each
symbolic, computational, or interpretive step.

`validation.py` checks dependency closure, coherence of dimensions for the
initial SI units, exact task and reference bindings, and coverage of every
endpoint and claim. Supported claims must trace to their requested inputs.
Numeric expressions contribute the operands actually used. Independent
endpoint answers travel separately from the
visible task. Numeric and textual endpoints use exact matching in this
contract. A trusted verifier checks each step's mathematics and applicability,
determines equivalence of different symbolic answers within the case domain,
and authorizes supported claims and refusal text. A successful receipt binds
the case, solution, reference set, verifier version, and checked step order.
Trust in the verifier and independent source comes from the caller's scientific
workflow.

The synthetic C01 fixtures exercise inverse CMJ mechanics, sensitivity at fixed
speed, and nonidentifiability at zero speed. A longitudinal case distinguishes
signed change, a case-specific error bound, practical meaning, and causal
identification. Run `uv run pytest -q tests/test_res936_reason_contracts.py`.
