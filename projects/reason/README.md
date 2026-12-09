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

## C02 synthetic problem environments

`environments()` returns seven reviewed, synthetic anchor cases.
`environments(seed)` returns one numerical variant per case for an unsigned
64-bit integer seed. The version, parameter label, and seed determine each
draw by SHA-256. These draws are discrete scenario inputs and carry no
population distribution. A receipt binds the version, scenario family,
archetype, cluster, seed, provenance, task, references, and authored solutions.
Variants and matched counterfactuals stay in the same cluster. Numerical
substitutions within an archetype do not constitute structural transfer.

| Cluster | Anchors and reasoning |
| --- | --- |
| `cmj-forward` | Combine signed net impulses of −45 and +225 N·s from rest for a 75 kg system. The resulting 2.4 m/s gives 32/109 m of ballistic apex rise at stipulated 9.81 m/s². The worked paths use either the intermediate velocity or direct substitution. The independent symbolic reference cross-multiplies to `2*g*m²*h = J²`. |
| `cmj-inverse` | Positive final velocity identifies 90 kg from 180 N·s and 2 m/s. Another 12 N·s at fixed velocity implies 6 kg more in the inverse estimate. The matched zero-excitation case changes only the impulse and velocity together. At zero, two distinct positive masses satisfy the equation and a nonzero perturbation has no finite solution at fixed zero velocity. |
| `longitudinal-cmj-pair` | The synthetic 282 and 318 mm estimates differ by +36 mm. Matched methods and stipulated ±10 mm bounds per session give a worst-case difference interval of [16, 56] mm. Switching the estimator removes comparability without changing the numbers. Withholding the follow-up bound retains comparability and leaves detectability unresolved. No branch establishes practical importance or causation. |
| `cmj-longitudinal` | In two matched from-rest trials, 144 and 162 N·s for a 72 kg system give modeled rises of 200/981 m and 225/872 m. The independent difference-of-squares reference gives +425/7848 m. A specific measurement-error model and a practical criterion would be needed for a stronger claim. |

Only `case.task` is visible to a solver. `case.reference` and
`case.worked_solutions` supply C03 and C04 with separate endpoint and claim
material. Synthetic scalar givens do not by themselves satisfy the input
conditions of the qualified scientific engine. The tests use qualified
fixtures to compare with the existing RES-69 absolute-change operation and the
CMJ estimator comparability route. The reference calculations use exact
arithmetic and are independent of those engine outputs. The same tests replay
the authored traces through the C01 contract. That replay does not extend
scientific authority to unreviewed derivations.

The mechanics use the supported-system vertical impulse convention and
ballistic rise relative to take-off. Flight-time height requires its own
assumptions about take-off and landing. The longitudinal bounds are stipulated
for one hypothetical protocol and athlete. Adding absolute error bounds
gives a worst-case interval without probabilistic assumptions. The sources
inform method and evidence scope. They supply no case thresholds or
population claims.

- Linthorne, *Analysis of standing vertical jumps using a force platform* (2001). [Primary paper](https://doi.org/10.1119/1.1397460)
- McMahon et al., *Understanding the Key Phases of the Countermovement Jump Force-Time Curve* (2018). [Institutional copy](https://salford-repository.worktribe.com/output/1382616)
- Hopkins, *Measures of reliability in sports medicine and science* (2000). [Paper record](https://pubmed.ncbi.nlm.nih.gov/10907753/)
- Bland and Altman, *Statistical methods for assessing agreement between two methods of clinical measurement* (1986). [Primary paper](https://pubmed.ncbi.nlm.nih.gov/2868172/)

Run `uv run pytest -q tests/test_res937_reason_environments.py`.

## C03 independent verification

`verify_environment(case, candidate)` validates a submitted C01 solution
against the reviewed C02 task and its separate endpoint references. It
reconstructs the visible task from the versioned scenario identity and reads
no authored solution content. It binds endpoint provenance to the reviewed
reference sources and independently recomputes their answers. It checks the submitted dependency graph in
topological order, recomputes each numeric step with exact fractions, and
expands the actual operands of each numeric endpoint back to case inputs.
Equivalent arithmetic is allowed with different step IDs and graph shapes.
A correct final number cannot hide an incorrect intermediate or a
numerically coincident substitution of different operands.

Symbolic equalities use bounded sparse Laurent polynomials with exact
coefficients. Division and cancellation require monomial factors whose
inputs are known nonzero in that C02 instance. A variable without a
numeric binding remains unconstrained for that purpose. This preserves
domain restrictions even when a later simplification would erase them.
Paired momentum and ballistic laws can justify elimination. Arbitrary
inequalities, general rational divisors, and unrestricted algebra are
outside the supported language. The caps are 64 steps, 128 nodes and depth
16 per expression, 64 polynomial terms, degree 16, and 512-bit exact
numerators and denominators.

The `reason-si-roundoff/1.0.0` endpoint policy allows a display difference
of at most `10^-14 * max(1, abs(exact value))` in the stipulated coherent
units, with an exact-zero and same-sign requirement. This is a float
transport allowance for the C02 scales and composed arithmetic. It is
many orders of magnitude smaller than C02's millimetre-scale case
distinctions. Domain, threshold, and scientific decisions use exact
arithmetic. C01 callers retain the original exact endpoint behavior
unless they explicitly supply an endpoint policy. The receipt binds the
versioned verifier and numerical policy, task, reference, and candidate
without changing historical V3 serialization.

The scientific policy re-evaluates the stated method, error bounds, and
identifiability witnesses. It uses bounded wording for C01's textual
findings and refusal fields. This gives deterministic interpretation
of the C02 statements and avoids treating arbitrary prose as
verified science. The registered claim engine independently refuses the
causal request on scalar-only inputs. C02's registered absolute-change
and estimator-comparability controls remain the qualified route for
typed engine inputs. The scalar scenarios supply no runtime authority
to invoke those operations. C03 uses standard-library exact arithmetic
and is independent of the separate formal RES-426 branch.

Run `uv run pytest -q tests/test_res938_reason_verifier.py`.
