# DynamisLM-Reason

Reason is the research project for mathematical and multistep scientific reasoning within the DynamisLM program. It shares the deterministic scientific foundation in `src/dynamislm/` and the optional Lean workspace in `formal/`; these are not duplicated here.

The research direction includes reviewed theorem tasks, fixed statements and provenance, held-out theorem families, and kernel checking of proof candidates. A proof of a formal model does not establish empirical scientific validity or correctness of the full Python implementation. See the [formal pilot and adoption boundary](../../formal/README.md#adoption-and-cost) and [program roadmap](../../docs/research/PROGRAM.md).

Reason V1 is closed: NO_CANDIDATE, independent qualification not activated, release NO_GO. The [closeout](../../docs/research/RES-950-REASON-V1-CLOSEOUT.md) indexes its evidence. There is no separate Reason V2. Reason is now one capability of the [integrated model](../../docs/research/PROGRAM.md#one-integrated-model), and this code and its evidence stay available to it.

The artifacts below cover synthetic development and local engineering. Scientific model evaluations follow the roadmap's separate gates. Run `./scripts/ci.sh` for shared repository QA and use the formal workspace commands for the optional build and finite correspondence checks.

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

## C04 supervision data card

**Version and purpose.** `reason-c04-corpus/1.0.0` is an intentionally small,
original synthetic Reason corpus for development, verification, and preparation
of the future C12 comparison. Each admitted train or development problem contributes exactly one
row to each supervision arm. Both arms share the same prompt and final answer.
The worked arm adds the verified steps and their endpoint and claim bindings.
Other verified derivations are available in a separate private audit file.
They do not add exposures to either arm. The corpus is reproducible for a
given private seed and exact implementation.

### Structure and split assignment

| Split | Problems | Scientific archetypes | Families and clusters | Verified derivations |
| --- | ---: | ---: | ---: | ---: |
| Train | 8 | 8 | 5 | 10 |
| Development | 2 | 1 | 1 | 2 |
| Qualification reserve | 2 | 2 | 2 | 2 |
| Total | 12 | 11 | 8 | 14 |

Train uses the seven C02 anchors once and adds asymmetric-flight inversion.
The latter derives take-off velocity from a landing displacement and then
computes apex rise. Its alternate derivation uses mean velocity plus the
half-interval change. Development cancels a shared additive calibration offset
symbolically, then propagates only the residual bounds. Its matched pair
changes the follow-up residual bound while preserving the prompt, estimator,
and underlying readings. The reserve contains separate families for inverting
a linear force ramp and tracking direction from nonzero initial velocity.
Numerical parameter choices within a family do not add structures or clusters.
Holding out these shallow families is a development control. The reserve is
too small for estimates of population or model performance.

Assignment is closed over the reviewed generators and their provenance.
Membership is disjoint by declared family, scientific archetype, and source
cluster, including descendants of each paired template. The audit also checks
normalized prompt templates and independently verified derivation graphs across
splits, and rejects duplicate visible problems and paraphrases with identical
structured givens and requests. Method citations are shared scientific
background and are not source-example lineages. Only committed exact protected
digest metadata is checked. Its current list is empty. No protected sources
or examples from Action or PSE were read or used. These checks cannot establish
universal independence from external corpora.

The original C02 generator, references, and C03 authority version remain in
place. The four added families have a separate verifier identity. Exact
reference calculations are independent of the submitted trace. The new
methods use the same Linthorne mechanics and Hopkins/Bland–Altman
measurement context cited above. They stipulate synthetic hypotheses and
bounds, with no empirical or third-party text used as supervision. Tests
challenge each family with incorrect numerics or claims and verify alternate
paths where supplied.

### Difficulty, token distributions, and coverage

Difficulty uses the longest verified dependency path of the primary trace and
the reasoning involved. A path of at least three steps or three requested
claims is deep. A two-step path, interpreted finding, or claim is composed.
Remaining cases are direct. Training has three composed and five deep cases.
Both development cases are composed. Private manifests retain per-instance
depth and difficulty, including the reserve.

| Split | Prompt tokens min/median/max | Answer-only target | Worked target |
| --- | --- | --- | --- |
| Train | 488 / 841.5 / 1002 | 71 / 319.5 / 397 | 370 / 767.5 / 1161 |
| Development | 692 / 692 / 692 | 290 / 290.5 / 291 | 784 / 784.5 / 785 |

Counts measure serialized UTF-8 JSON segments separately, with no added
chat-template or special tokens, using the pinned SmolLM3 tokenizer revision
`a07cc9a04f16550a088caea529712d1d335b0ac1` and Tokenizers 0.21.1. No model was
loaded. Qualification token distributions remain in its private manifest.
Token counts are diagnostic and do not prescribe the future C12 template
or budget. [Pinned tokenizer files](../action/experiments/a0/a02/tokenizer-files-v1.json)

Every admitted problem and all 14 authored derivations pass independent
verification. Train has nine distinct verified derivation graph shapes, with
two separate derivations each for the forward CMJ and asymmetric-flight
problems. Development has one graph shape across its matched pair. Graph
shapes and scientific archetypes are reported separately. Train has three
supported claims, four partial refusals, and six full refusals across four
claim-bearing problems. Development has two supported uncertainty
interpretations, including a verdict that positive change is unestablished.
The reserve asks for quantities and a direction finding. There is no
empirical verification or inference result.

The shortcut audit found three groups with identical questions and different
final targets, and one group with identical numeric inputs and different
targets. The projection excludes scenario and task IDs, private references,
receipts, and duplicate adjudication notes. The tests also check for directly
copied final conclusions in the solver-visible prompt. These collision
checks expose specific shortcuts and leave other shortcut risks unmeasured.

### Rights, exposure, and private replay

Only original synthetic instructions, numbers, and worked reasoning are
rendered. Source and methodological citations are recorded as provenance.
The RES-416 exact-byte diagnostics return `EVIDENCE_REQUIRED` for every
export. Internal corpus construction supplies no production training grant
or independent rights clearance. Future use requires the existing live
admission gate. [RES-416 policy](../../docs/operations/TRAINING_ADMISSION.md)

C02 anchors already had repository exposure. The extension generator and
QA examples are reviewable in Git. The reserved production instances use a
separate private seed. The generator and independent verifier mechanically
process them at construction. Candidate access, human review, and independent
custody have not been established. The reserve is a local private holdout
with known family designs. Anyone with access to its seed or artifacts can
reconstruct or inspect it. The reserve is held for future qualification.

Build into a new directory outside all Git worktrees. Supply the pinned
local tokenizer JSON. Train and development can be rebuilt byte-for-byte
without any reserve access. Add a private unsigned 64-bit seed file only
when constructing or replaying a reserve. The build
writes owner-only files and directories. `report.json` is the completion
marker. Each partition has its own exact-byte manifest, rights and exposure
entries, and separate reference file. The qualification subdirectory,
contains prompt-only tasks and a private reference sidecar. It has no
answer-only or worked training rows. Keep that directory and
seed away from candidate developers and training consumers.

```text
uv run --group tokenizer-check python -m projects.reason.supervision \
  --output /private/new-c04-build \
  --qualification-seed-file /private/qualification-seed \
  --tokenizer /private/pinned-tokenizer.json
```

Run `uv run pytest -q tests/test_res939_reason_supervision.py` using the
public QA seeds. The actual corpus bytes and reserve references live
outside Git.

## C05 local inference profile

The primary C05 serving profile is `reason-local-gguf/1.0.0`, Qwen3-1.7B
with the official Q8_0 GGUF and pinned llama.cpp Linux CPU server.
`projects.reason.gguf_profile.PRIMARY_PROFILE` binds the native tokenizer
and model revision, serving artifact, executable, context, decode
settings, and thread count. The profile identity is
`sha256:d51e18a8df132c470eab739463fbffced394a1692139e2a2d4b820e5686a6192`.

### Artifacts and execution

| Role | Pinned identity |
| --- | --- |
| Native initialization and tokenizer | `Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Serving weights | `Qwen/Qwen3-1.7B-GGUF@90862c4b9d2787eaed51d12237eafdfe7c5f6077`, `Qwen3-1.7B-Q8_0.gguf`, SHA-256 `061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a` |
| Serving executable | llama.cpp `0a59041a37667478c8dd35f5b37ed264455372ef`, local `llama-server` SHA-256 `2ebf8f5541a5ba931e5c45cfac1ffc81b992bf98a8af556b4a259a98979a7941` |
| Continuity and compact screens | `HuggingFaceTB/SmolLM3-3B@a07cc9a04f16550a088caea529712d1d335b0ac1` and `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca` |

Weight, config, generation-config and tokenizer pins are in
[`local_profile.py`](local_profile.py). The native snapshots and separate
GGUF bytes live outside Git. The native Qwen snapshot retains BF16
safetensors and 28 instances each of `q_proj`, `k_proj`, `v_proj` and
`o_proj` for later PEFT work. The publisher's GGUF is an independently
pinned serving artifact. Structural and tokenizer checks do not establish
weight equivalence or adapter parity. Any future LoRA uses the separately
pinned native initialization, subject to its own authorization.
[Native Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) ·
[Qwen3-1.7B GGUF](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/tree/90862c4b9d2787eaed51d12237eafdfe7c5f6077) ·
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) ·
[SmolLM3](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/tree/a07cc9a04f16550a088caea529712d1d335b0ac1)

The observed host is Linux x86-64 on an AVX2 Ryzen 5 5600G with 19 GiB
usable RAM and eight logical CPUs. The renderer uses CPython 3.13.13,
Transformers 4.53.0, Tokenizers 0.21.1, and the separately pinned
RES-746 CPU runtime, including PyTorch 2.14.1+cpu and PEFT 0.16.0.
The server was built with GNU 13.3.0 and CMake 3.28.3, using native CPU
instructions, OpenMP, and static llama/ggml libraries. CUDA, HIP, Metal,
Vulkan, SYCL, OpenSSL, and the bundled UI were disabled. The host glibc
is 2.39. Run flags disable device and op offload and bind an owner-only
Unix socket in offline mode. The server receives the checked prefix token
array with caching disabled. It never reapplies a chat template. A
timed-out transport raises, with server disposal on context exit.
[Pinned llama.cpp server interface](https://github.com/ggml-org/llama.cpp/blob/0a59041a37667478c8dd35f5b37ed264455372ef/tools/server/README.md)

### C04 formatting and budgets

The C04 serialization report reached 1,002 prompt tokens and 1,161
worked-target tokens before template overhead. Retokenizing only the 10
matched train/development pairs with the Qwen template and EOS gives
the following counts.

| Split | Formatted prompt min–max | Answer-only including EOS | Worked including EOS |
| --- | ---: | ---: | ---: |
| Train | 522–1,070 | 74–400 | 375–1,184 |
| Development | 731–731 | 295–296 | 793–794 |

The frozen limits are 2,048 prompt tokens, 1,792 new tokens and a 4,096
token context. The prompt allowance covers the measured template overhead
and leaves room for longer future prompt assembly. The new-token
allowance leaves 608 tokens above the longest observed worked target.
Oversized input is rejected without truncation. The profile serves with
thinking mode disabled and retains the model's empty thinking scaffold.
The visible worked target follows that exact prefix and a single
supervised EOS. The independent encoded target must reproduce the serving
prefix and round-trip byte-for-byte. The same pinned data showed SmolLM3
maxima of 1,034 prompt and 1,162 worked-target tokens including EOS.
The continuity tokenizer's pad ID is 128012, equal to EOS, despite the
checkpoint's generation-config pad default of 128004.

The census reads only exact C04 train/development manifests and verifies
each paired input digest. It performs tokenization only. The qualification
reserve and its seed were never accessed. The live RES-416 training-use
gate remains unchanged. No C04 data was used for inference.

### Comparative engineering smoke

These are CPU engineering measurements with fictional transport and
parcel-label prompts. Outputs were used only to classify stopping and
record token-ID digests. The native comparison probes ran on a loaded
development host, including concurrent low-priority build activity for
part of the comparison. Rates characterize the observed runs.

| Configuration | Long prompt / new tokens | Decode tok/s | Peak RSS | Result |
| --- | ---: | ---: | ---: | --- |
| Qwen3-0.6B native FP32 | 1,464 / 192 | 0.98 | 4.60 GiB | EOS and length observed |
| Qwen3-1.7B native FP32 | 1,464 / 192 | 0.61 | 10.02 GiB | EOS and length observed |
| Qwen3-1.7B FBGEMM dynamic int8 | 1,464 / 192 | 1.42 | 10.02 GiB incl. conversion | Length observed |
| SmolLM3-3B native FP32 | Bounded probe | — | 14.29 GiB observed | 480 s timeout after checkpoint load, swap observed |
| Qwen3-1.7B Q8_0 CPU | 1,464 / 192 | 7.22 | 2.23 GiB server, 0.44 GiB renderer | EOS and length observed |

Q8_0 loaded and verified in 24.10 s on the observed run. The long probe
used 19.79 s of prompt processing and 46.24 s total. All three raw-engine
tokenizer probes matched HF IDs, including the Unicode unit/reference
fixture and long fixture. The primary combines this operational headroom
with the 1.7B architecture, exact C04 prompt/target parity, and a separate
native PEFT-compatible initialization. None of these observations
establish scientific answer quality or checkpoint superiority.

**Capacity decision: GO for local engineering.** The full-budget fixture
processed 2,024 prompt tokens and generated the full 1,792-token cap
without context shifting. Prompt processing took 28.09 s, decoding
sustained 6.31 tok/s, and the call took 312.06 s against a 600 s deadline.
Offline artifact verification and engine readiness took 15.03 s on that
run. Server and renderer peak RSS were 2.23 and 0.44 GiB respectively,
measured separately. The length probe suppresses EOS to exercise the
cap. The regular short probe stopped on EOS. The runtime rejects an
early EOS reported by a length probe. A separate confirmation run passed
this check and reproduced both short and 192-token output ID digests. The selected checkpoint uses a
4,096-token context with 3,840 tokens allocated across the separate
prompt and generation limits.

The dynamic-int8 comparator derives 197 qint8 linear modules in memory
from the native snapshot. The observed integer weight signature is
`a959b1704111ad356a751b30dc7cae39bb29259929169ae08c21839e6c95c357`.
The frozen serving weights are the separately identified Q8_0 bytes.
Early startup failures and interrupted sampling-default probes are
excluded. All tabulated native measurements explicitly disable
Transformers pretrained sampling defaults.

Reproduce from the checkout with the pinned local interpreter,
`PYTHONPATH` including the checkout's `src`, and exact artifacts:

```text
python -m projects.reason.profile_smoke --candidate qwen17 \
  --model-directory /private/native-qwen17 \
  --gguf-weights /private/Qwen3-1.7B-Q8_0.gguf \
  --llama-binary /private/llama-server --smoke
```

Add `--capacity` for the bounded full-generation-budget engineering probe.
Use `--count-c04` with the verified C04 build root for tokenizer-only
diagnostics. This command rejects linked files and any change to the
two accepted manifests. It has no model-loading or model-generation path.
Enter `open_gguf(native_directory, weights, binary)` to obtain a local
engine with `generate(text)`. Use
`aligned_target` for the corresponding serving prefix and supervised
target tokens. These interfaces supply C06 and C07 with a profile.

## C06 bounded inference

`projects.reason.inference.run_reason(engine, case)` runs a public C02 or
C04 engineering case with the pinned engine from `open_gguf`. The direct
arm uses the exact C04 task projection. A final response in any arm uses the
C04 worked target with `answer`, `steps`, `endpoint_bindings`, and
`claim_bindings`. The parser reconstructs the C01 types and binds the
candidate to the request before the independent verifier checks each step,
endpoint and requested claim. An accepted partial or full scientific
refusal has its own outcome and a verification receipt.

The autonomous arm advertises a finite tool catalog. A tool turn is one
JSON object with a `tool` member that names an operation and specifies
visible `input_ids`. The `calculate` operation also takes a C04 expression
tree. Tool feedback comes only from the dispatcher. The oracle arm accepts
an explicit caller-authored sequence of requests and labels its results as
oracle assistance. The direct and autonomous prompts use task givens and
contain no independent answers, authored derivations, or oracle selections.

Scalar arithmetic uses the bounded exact Reason algebra and coherent
units. Later tool turns can compose new expressions over the visible scalar
inputs. A registered scientific operation requires task-bound typed
observations and separately supplied analysis context. The RES-69 absolute
change route verifies RES-70 authorization and dispatches the registered
operation on the qualifying longitudinal support. To verify a typed task's
final solution, `run_typed_reason` also requires separate C01 endpoint
references and a trusted C01 verification authority. The scalar runner
always uses its fixed C03 or C04 verifier.

Each generation records its rendered prefix digest, output token digest
and stop state. Each tool turn binds its source arm, request, operands and
outcome. Context use sums the rendered prefix and generated tokens across
all calls, including repeated prefixes. If the backend cannot report how
many tokens it decoded, the receipt charges the reserved output limit.
An autonomous request denied by the tool budget is recorded without
dispatch. Effective per-call caps also respect the C05 prompt, context,
generation and timeout limits.

Run `uv run pytest -q tests/test_res941_reason*_inference.py` for scripted
CPU transport and synthetic engineering replay. Representative checkpoint
smoke, protected qualification and scientific model evaluation are outside
this engineering replay.

## C07 target-only supervised fine-tuning

`projects.reason.sft.train` accepts one C04 `SupervisionArm`, the C04 bundle
root, the pinned native Qwen3-1.7B snapshot, and a new private output directory
outside Git. For owner-authorized internal development it reconstructs the
original public TRAIN pair, independently verifies each primary worked
solution, checks public train/development isolation, and requires exact shard
bytes. The loader opens only the selected regular file under `train/`.
The two arms use the same question bytes, problem keys, and final answers.
The explicit grant path still uses live RES-416 admission. Development and
qualification remain outside the loader's admitted split.

Reason tokenizes the task through the same direct prompt and non-thinking
chat prefix as C05/C06. Each example has an explicit first supervised
token and ends with one tokenizer EOS. Answer-only data supplies the C04
answer projection. Worked data supplies the verified C04 worked projection.
The loader admits neither tool history nor tool observations into either
target. Shared Action mechanics run one unpadded sequence per forward pass
and compute summed cross-entropy over the shifted target suffix only.
The optimizer normalizes the accumulated loss by supervised tokens in
each deterministic token-budget batch. The frozen Action source and
training contract stay unchanged.

RES-947 prepares the opt-in configuration
`CheckpointedSftConfig(batch_tokens=2253, seed=943)` through the existing Python
`train` API with `stop_at=1` for each matched arm. It records the distinct
`reason-sft-checkpointed/1.0.0` protocol and uses the shared non-reentrant
gradient-checkpointing path. The default configuration retains its existing
protocol identity and behavior. The tiny-model masking, finite-update, and
exact-resume tests exercise both configurations. A native feasibility run
uses ordinary process supervision with the pinned four-thread CPU runtime,
a per-arm deadline, a conservative monitored memory budget and host
headroom. These checks do not provide kernel-enforced isolation.
Measure native peak memory and update duration during the diagnostic.

The Reason configuration owns the shuffle seed, epochs, forward-token
budget and learning rate. LoRA starts on native `q_proj` and `v_proj`
with rank 4, alpha 8 and dropout 0.05. Only FP32 adapter parameters are
optimized. The checkpoint contains safetensors adapter weights and the
optimizer, schedule and RNG state. Resume takes a `ResumeCheckpoint`
containing the archive path and previously retained SHA-256. It binds the
exact native initialization, arm, admission path, token data, training configuration,
and runtime before continuing the original schedule.

`metrics.json` reports cumulative and per-session example exposures,
forward input tokens, supervised tokens and optimizer updates. Forward
input tokens count the IDs actually passed to the model, including the
prompt and target prefix up to the token before EOS. Supervised tokens
include EOS. Exposure counts repeat visits to an example independently
of distinct problem identity and optimizer updates.

Use `tests/test_res942_reason_sft.py` for the engineering checks. The two
optimizer cases require an environment with CPU-only PyTorch, Transformers
and PEFT. They initialize a tiny random Qwen3, compare loss to a padded
reference with prompt and padding labels masked, and compare uninterrupted
and resumed adapter, optimizer, scheduler and RNG state exactly.

C07 checkpoints are native PEFT artifacts. C05's pinned Q8_0 GGUF and
`LocalGguf` are inference artifacts. A future adapter-serving gate must bind
the adapter to the exact native base and tokenizer, validate its loading or
conversion on the selected serving runtime, and qualify any new numerical
or behavioral claims separately. This training integration establishes
token-boundary and optimizer mechanics on engineering fixtures.

## C08 independent reasoning evaluation

`projects.reason.evaluation` exposes `public_cases()`, `evaluate_control`,
`evaluate_model`, `evaluate_receipt`, `evaluate_prediction`, and
`compare_treatments`. The public
panel uses the C02 anchors, two fixed numerical substitutions per C02
archetype, and the public C04 structures. The cases retain their original
cluster assignments. The C04 transfer stratum introduces structures beyond
C02 and has public engineering exposure.

**Principal outcome.** Joint scientific correctness is one outcome per
worked-response attempt. It requires the independent C03/C04 verification
of the complete worked response and preservation of the independently
scored final scientific answer. Case reports retain separate mathematical
validity, intermediate steps, assumptions, applicability, operand
grounding, autonomous computation, endpoints, claims, and refusal.
Use final-answer joint correctness, endpoint correctness, and claim
preservation to compare the C04 answer-only and worked targets. Answer-only
results have unobserved worked reasoning and no principal worked outcome.
The direct prompt is the same C04 projection for both targets. Use
`evaluate_prediction` for an existing C04 output. It carries the
offline-prediction label and has no inference or tool attribution.

**Comparators.** The conventional control executes the scalar calculations
in the accepted scientific policy over the visible givens. It leaves
non-computational endpoints and claims unfilled. The fixed always-answer
control attempts every endpoint and asserts every requested level. The
always-refuse control withholds endpoints and refuses every claim. The
matched retrieval arm adds one version-bound public method card to the
direct task and uses the same target format and budget as its direct
partner. The autonomous arm accepts requests emitted by the solver. The
oracle arm receives an explicit caller-authored plan and has its own
label and resource counts.

**Receipts.** The audit retokenizes each reconstructed prompt, checks
response IDs and stopping, and independently replays the exact request
from the model's text or the oracle plan. It checks the recorded tool
result, attribution, inputs, provenance and cumulative resource use.
The terminal worked candidate and verification receipt are bound by
independent replay. Autonomous computation credit requires an audited
autonomous call whose operands and units match a relevant, grounded
computation in the candidate trace. Receipt replay establishes reproducible
consistency with a trusted recorder and tokenizer. Measurements of elapsed
time come from the recorder.

**Denominators.** Supply the entire planned case tuple to
`compare_treatments` and index each arm's results by task ID. An absent run
becomes an incomplete attempt. Malformed, truncated, incomplete, refused,
and incorrect outputs remain in the requested-outcome denominators.
The comparison binds the planned case inventory and treatment declarations.
Runtime results need their audited evidence to contribute positive scores.
Unobserved trace diagnostics retain their own counts. Comparison summaries
report case counts, observed pairs, and independent clusters. Each paired
effect averages within a cluster before weighting clusters equally. The
seeded percentile bootstrap resamples whole clusters and omits intervals
with fewer than two observed clusters. Intervals describe this synthetic
panel. Difficulty uses the C04 rule on the verified primary reference
trace. Counterfactual groups require the corresponding final answers
across the matched evidence or excitation conditions. Numerical robustness
requires the numerical endpoints across the predeclared same-archetype
substitutions and anchor. The report also stratifies public structural
transfer and summarizes audited generation, tool, token, and time costs.

Run `uv run pytest -q tests/test_res943_reason*.py` for scripted predictions,
receipt tampering, scientific counterexamples, and paired replay. All C08
fixtures are public synthetic engineering cases. Private qualification
material and any future model or adapter campaign remain subject to their
existing gates.

## C09 pipeline and artifact replay

Run the entry points from the repository root. The public fixture uses the
existing C02/C04 cases, authored scripted responses, one scripted tool request
per autonomous case, explicit oracle requests, and the conventional control.

```bash
pilot_root="$(mktemp -d)"
experiment="$pilot_root/engine-fixture"
manifest="$(uv run python -m projects.reason prepare --fixture --output "$experiment")"
uv run python -m projects.reason generate --experiment "$experiment" --manifest-sha256 "$manifest" --session-seconds 30 --limit 4
uv run python -m projects.reason generate --experiment "$experiment" --manifest-sha256 "$manifest" --session-seconds 30
uv run python -m projects.reason verify --experiment "$experiment" --manifest-sha256 "$manifest"
uv run python -m projects.reason score --experiment "$experiment" --manifest-sha256 "$manifest"
uv run python -m projects.reason replay --experiment "$experiment" --manifest-sha256 "$manifest"
```

Keep the following artifacts together outside the Git worktrees.

| Artifact | What it binds |
| --- | --- |
| `experiment.json` | Exact source revision, fixture working-tree fingerprint when applicable, case inventory and independent references, frozen treatments and oracle plans, model and tokenizer identities, runtime profile, budgets, and scoring versions. Retain the printed SHA-256 separately. |
| `ledger.sqlite3` | Sessions, one slot per case and treatment, pre-dispatch reservations, prompt and output bytes, token IDs, generation and tool receipts, verification receipts, and completed or interrupted slot status. |
| `session-receipts/` | Write-once close receipts for observed session time. The ledger binds their exact hashes. |
| `verified.json` | Logical ledger digest, manifest digest, receipt replay outcomes, and charged session, generation and token use. |
| `scores.json` | C08 paired reports tied to the exact verification receipt. Replay independently regenerates both reports and checks the saved bytes. |

Generation exclusively locks the ledger. Repeating the generate command picks
the next unused slots. An interrupted slot remains a failed attempt in the
planned denominator. Its reserved dispatch counts against the generation cap,
and a dispatch without a completion is charged its reserved output tokens.
A normal session records its measured elapsed time, including engine startup,
tool dispatch, inference, and shutdown. Recovery charges the reserved duration
of an unclean session and retains the unknown-completion count. After an
unclean real-weight exit, establish that the prior offline runtime has stopped,
record the incident in the pilot timing ledger, and include
`--prior-runtime-stopped` with the resumed generation command. Verify seals the
completed matrix. An overrun remains in verification evidence and blocks score
publication. Score and replay use the evaluator's original treatment and
trace distinctions. The replay commands require only the pinned native tokenizer
snapshot for real-weight records. The fixture uses its own deterministic tokenizer.

### Prepare public supervision and expose C07 training

```bash
uv run --group tokenizer-check python -m projects.reason prepare-supervision \
  --tokenizer "$c04_tokenizer_json" --output "$pilot_root/c04-public"
"$reason_python" -m projects.reason train --native "$native_snapshot" \
  --bundle "$pilot_root/c04-public" --arm worked \
  --output "$pilot_root/authorized-training"
```

Use the pinned tokenizer file from C04 and the pinned CPU runtime from C07.
Set `PYTHONPATH` to include the checkout's `src` when using its separate Python
environment. The supervision command writes the original C04 train and
development manifests and report. The training command delegates to C07, which
rebuilds and verifies the exact selected internal TRAIN shard before loading
weights. Supplying `--grant` selects live RES-416 admission instead.
It writes the existing optimizer and adapter artifacts and `metrics.json`. To
resume, use a new output directory and supply `--resume` and the retained
`--resume-sha256` of the exact checkpoint. The root suite exercises the denied
production path. The tiny random CPU fixture exercises the same command with
test-local admission and initialization in the optional C07 CPU environment.

### RES-934 pilot handoff

The C10 readiness record gives the
[exact seven-case proposal and commands for owner authorization](../../docs/qualification/RES-945-REASON-V1-READINESS.md#exact-res-934-owner-proposal).

The pilot requires C10 readiness and separate owner run approval. After those
gates, use the pinned local Python, native Qwen snapshot, GGUF, and llama-server
from C05. Run the accepted throughput smoke on its separate engineering inputs
before freezing the evaluation workload.

```bash
export PYTHONPATH="$PWD/src"
timing="$pilot_root/pilot-wall-seconds.log"
/usr/bin/time -a -o "$timing" -f 'smoke %e' "$reason_python" \
  -m projects.reason.profile_smoke --candidate qwen17 --smoke \
  --model-directory "$native_snapshot" --gguf-weights "$gguf_weights" \
  --llama-binary "$llama_server" > "$pilot_root/smoke.json"
"$reason_python" -m projects.reason cases > "$pilot_root/public-cases.json"
```

A completed GGUF smoke uses two actual generations. Count dispatched calls
from interrupted smoke attempts conservatively as well. Record startup and
replay work in the pilot timing log. Use throughput and the remaining envelope
to freeze complete paired scenario clusters before any evaluation generation.
Keep the pilot within two hours and 96 total actual generations, including
smoke, retries, iterative tool calls, and any oracle runs. The case and cluster
ceilings are 48 and 12. Choose a feasible subset of the available public
inventory, and reduce the workload if complete pairs do not fit.

Write the frozen plan as `pilot-spec.json`. This example shows one complete
inverse-mechanics pair and the keys required by the CLI. Select and budget the
actual panel using the measured envelope.

```json
{
  "backend": "pinned-gguf",
  "authorization": "<retained owner approval reference>",
  "case_ids": [
    "synthetic-c02-cmj-inverse-control-anchor",
    "synthetic-c02-cmj-inverse-zero-excitation-anchor"
  ],
  "treatments": [
    {"label": "conventional", "arm": "conventional"},
    {"label": "direct", "arm": "direct",
     "budget": {"max_generations": 1, "max_seconds": 240}},
    {"label": "assisted", "arm": "autonomous",
     "budget": {"max_generations": 2, "max_tool_turns": 1, "max_seconds": 480}}
  ],
  "pairs": [["conventional", "direct"], ["direct", "assisted"]],
  "max_generations": 6,
  "max_seconds": 2400,
  "session_seconds": 1800
}
```

Set `max_generations` and `max_seconds` to the evaluation envelope remaining
after the separate smoke and allowances for verification, scoring and replay.
Freeze the per-session reservation in `session_seconds` and leave capacity
for another session if the pilot plans to resume after interruption.
The CLI checks worst-case model calls against the frozen maximum. The session
reservation includes startup and enough time for each started attempt. Each
arm is evaluated on every frozen case. A separately declared `oracle` arm
requires an `oracle` map from every selected case ID to its explicit request
array. Matched retrieval requires the direct treatment with the same target
and budget.

```bash
experiment="$pilot_root/evaluation"
manifest="$("$reason_python" -m projects.reason prepare \
  --spec "$pilot_root/pilot-spec.json" --output "$experiment")"
printf '%s\n' "$manifest" > "$pilot_root/experiment.sha256"
/usr/bin/time -a -o "$timing" -f 'generate %e' "$reason_python" -m projects.reason generate \
  --experiment "$experiment" --manifest-sha256 "$manifest" --session-seconds 1800 \
  --authorization "$owner_approval_reference" --native "$native_snapshot" \
  --weights "$gguf_weights" --binary "$llama_server" > "$pilot_root/generation-session-1.json"
for stage in verify score replay; do
  /usr/bin/time -a -o "$timing" -f "$stage %e" "$reason_python" -m projects.reason "$stage" \
    --experiment "$experiment" --manifest-sha256 "$manifest" --native "$native_snapshot"
done
```

Use another measured generation session if the progress report shows unused
slots and the reserved envelope permits it. Keep each session report, the
approval reference, the smoke receipt, the saved plan and digest, the ledger,
the verification and score files, and the timing log. The CLI carries the
owner approval reference supplied by the operator into generation.
The pinned loader checks the runtime and exact local model artifacts.

### Root QA

```bash
uv run --group tokenizer-check pytest --collect-only -q
uv run python scripts/test_shards.py --check
uv run python scripts/test_shards.py fast
./scripts/ci.sh
```

Reason tests are collected under root `tests/` and assigned once by the existing
hosted partition. Root Ruff and mypy cover the entry points, ledger, and replay
modules. Run the optional tiny training fixture with the C07 CPU environment
using `python -m pytest -q tests/test_res944_reason_pipeline.py -k tiny_random_cpu_fixture`.

## RES-947 opt-in supervision representations

C04 sorts JSON keys, so a worked target emits its answer (claims first) before
its derivation. `representation.py` adds two separately versioned opt-in
representations for exploratory development. `reason-steps-first/1.0.0`
reorders the exact C04 objects so steps precede the answer and endpoints
precede claims. `reason-compact/1.0.0` removes type tags, nulls, unit-identity
boilerplate and the duplicated answer. Compact text expands syntactically to
the exact C04 bytes, using model-supplied values only. The unchanged C06
decoder and C03 verifier then check it.

Because the C03 verifier sorts steps by declared dependency itself, both new
representations add `require_emission_order`. Every declared step dependency
must name a step emitted earlier. Independent steps may appear in any order.
Endpoint, claim and identifier-list order remain encoder conventions and are
not enforced. C04 bytes, hashes, exports, admission,
C07 training and the verifier are unchanged. Only the singleton pilot path
below selects the new formats, for the frozen pilot arms. Measurements and the proposed next experiment are in
[the RES-947 record](../../docs/research/RES-947-SUPERVISION-REPRESENTATION-AND-NEXT-EXPERIMENT.md).
Run `uv run pytest -q tests/test_res947_reason_representation.py`.

## RES-947 singleton pilot training (C07 extension)

The owner authorized development use of the five original, internally generated
synthetic pilot TRAIN shards (arms B to F) and an opt-in singleton schedule.
Arm A is never trained. This section adds engineering only; it does not run the
pilot.

### Singleton schedule

The shared trainer's `batches()` keeps its historical greedy token-budget
behaviour whenever the optimizer specification has no `schedule` key. That
covers the Action specification and every existing Reason configuration, so
their specification hashes and checkpoints are unchanged. With
`"schedule": "singleton"`, each optimizer update takes exactly one example, in
the same `seed + epoch` shuffle. Any other `schedule` value is rejected.

In singleton mode `batch_tokens` never joins examples. It still bounds each
single example's forwarded tokens, and an oversized example fails closed rather
than being trained alone. The pilot sets it to the C05 context limit (4,096).
Every aligned example already fits inside that limit, so the bound never
excludes a valid row.

`PilotSftConfig` is a `CheckpointedSftConfig` fixed to the frozen plan:
seed 943, learning rate 2e-4, one epoch and batch-token bound 4,096. It is the
only configuration whose specification carries the singleton schedule. Its
training protocol is `reason-sft-pilot-singleton/1.0.0`. The C04 `train` API
refuses it.

### Admission and identity

`sft.train_pilot(snapshot, bundle, output, *, arm, resume, stop_at, deadline,
emit)` reads only `<bundle>/pilot-train/<arm>.jsonl`. Before any weights load, it
runs the following checks:

1. It rebuilds the arm's rows with `pilot_experiment.training_rows`, which
   verifies every worked solution.
2. It requires the exact `shard_bytes`. It opens the file without following
   links, rejects non-regular files and size mismatches, and reads at most
   len+1 bytes.
3. It requires `audit_pilot()` to pass.
4. It checks that every row is a member of exactly the pilot TRAIN inventory.
   No case ID or prompt key may match a pilot or C04 development case.

The reserve is never generated. Qualification exclusion uses public identities
only: the pilot scenario version, the `synthetic-c12-` namespace and the sealed
generator's `RESERVED_NAMES`. The custodian-run reserve isolation check remains
a separate requirement.

The CUDA profile uses the same internal admission path and also checks the five
frozen shard digests. Supplying an explicit grant still requires live RES-416
verification.

Each checkpoint identity binds the following:

- the curriculum and experiment versions;
- the owner-approved frozen plan digest
  `sha256:46c19823e3b688c723e8ba77d604242345ed3ac11fc9b286824cf8f92a7bd795`;
- the arm, representation and target kind;
- the corpus SHA-256;
- the native initialization and token profile;
- the training configuration hash and training protocol;
- the schedule, and the canonical hash of the ordered example keys.

The singleton order must equal `matched_order(128, 943)`, the same for every
arm. Resume refuses any difference. `deadline` is an absolute
`time.monotonic()` value. The shared loop stops at an update boundary and
checkpoints, and the default `inf` keeps the earlier behaviour.

`metrics.json` reports the following:

- example exposures;
- optimizer updates;
- input and supervised tokens;
- `completed`, `next_step` and `total_steps`;
- the checkpoint SHA-256.

A completed pilot arm reports 128 exposures and 128 updates.

### Commands

```bash
"$reason_python" -m projects.reason prepare-pilot-shards --output "$pilot_root/pilot-bundle"
"$reason_python" -m projects.reason train-pilot --native "$native_snapshot" \
  --bundle "$pilot_root/pilot-bundle" --arm D-steps-first-worked \
  --output "$pilot_root/train-D" --deadline-seconds 21600
```

`prepare-pilot-shards` writes the five shards and `pilot-train/manifest.json` into
a fresh 0700 directory outside Git. The manifest records each arm's digest, the
curriculum version and the plan digest. To resume, use a new output directory
and supply `--resume` and `--resume-sha256`.

`tests/test_res947_pilot_sft.py` exercises every arm on a tiny random Qwen3 with
the fixture tokenizer. It covers all 128 real rows per arm, without truncation.
The tests check the following:

- counts and order;
- target-only loss;
- that the foundation weights are unchanged;
- exact resume after a stop cursor (B) and after an expired deadline (D);
- that identity mismatches are refused;
- adversarial admission negatives.

The tiny-model tests need the C07 CPU environment and are skipped without
PyTorch.
## RES-947 custodian reserve isolation runbook

The RES-946 reserve custodian runs this check before any pilot execution. Run it from a
clean checkout of the commit under review. The seed file is the existing private RES-946
qualification seed file. The key file holds 32 random bytes as 64 lowercase hex characters,
in a separate private file outside Git that the custodian retains:

```sh
(umask 077; python3 -c 'import secrets; print(secrets.token_hex(32))' > /private/path/c12-commitment.key)
uv run python -m projects.reason reserve-isolation \
  --qualification-seed-file /private/path/qualification.seed \
  --commitment-key-file /private/path/c12-commitment.key
```

- The tool prints exactly one canonical JSON line. It writes no files and never prints
  reserve cases, labels, answers, names, values or exception text.
- The custodian returns only that JSON line, which holds the result, the per-check
  booleans, public identifiers and a keyed reserve commitment.
- The evidence carries `"independent_custody": false`. Only a run by a separately approved
  independent custodian can support a different custody statement, and this tool never
  emits one.
- Exit code 0 means PASS. A `FAIL`, any `false` or `null` check, or any `failure_code`
  blocks pilot execution. Thresholds and definitions must not be relaxed to obtain PASS.

Check definitions are fixed in
[the RES-947 record](../../docs/research/RES-947-SUPERVISION-REPRESENTATION-AND-NEXT-EXPERIMENT.md)
under "Custodian reserve isolation check". Run
`uv run pytest -q tests/test_res947_reserve_isolation.py`. The tests use arbitrary test
seeds only.

## RES-947 accelerated adapter serving (engineering only)

`adapter_serving.py` serves a Reason LoRA on the pinned GGUF base. It adds a new,
separately versioned identity, `reason-local-gguf-lora/1.0.0`. The base-only
`PRIMARY_PROFILE` and its identity are unchanged.

The identity binds:

- the native profile and the base GGUF (source, revision, file, SHA-256);
- the pinned `llama-server` (revision `0a59041a`, binary SHA-256);
- the pinned `convert_lora_to_gguf.py` (SHA-256) and F32 output;
- the LoRA contract, the server flags, the request-scale policy and decoding;
- every adapter's PEFT config, PEFT weights and GGUF SHA-256.

Real-weight execution is not authorized. Everything below was run only on a
synthetic tiny fixture.

### Conversion

`convert_adapter` runs the pinned converter under an explicit interpreter. It
uses `-B`, an offline environment and a private staging directory. It fails
closed unless all of the following hold:

- The llama.cpp checkout is at the pinned revision and clean, and both
  converter scripts match their SHA-256.
- The native snapshot matches its pinned inventory.
- The adapter directory holds exactly `adapter_config.json`,
  `adapter_model.safetensors` and `metadata.json`.
- The config matches an **exact allow-list**: the 31 keys that PEFT 0.16.0
  writes for a LoRA, each with its one admissible value and JSON type. Any
  other key is rejected, including keys from later PEFT versions such as
  `target_parameters` or `ensure_weight_tying`. A missing key is also rejected.
  The required values are:
  - rank 4, alpha 8, dropout 0.05, targets `q_proj` and `v_proj`;
  - bias `none` and `inference_mode` true;
  - `init_lora_weights` true;
  - no modules to save, rsLoRA, DoRA, QALoRA, `lora_bias`, layer replication,
    rank or alpha patterns, layer selection, exclusions, LoftQ, CorDA, EVA or
    Megatron;
  - a non-empty base name.

  The contract is derived from `sft._spec`, not restated. JSON inputs reject
  duplicate keys.
- Every tensor is F32 with the expected shape, for every layer.
- `metadata.json` names this base (`native_initialization`) and the exact
  weight digest.

Only the base `config.json` is staged as `--base`. No base weights are read.
After conversion, the GGUF header is parsed: it must be a `lora` adapter with
alpha 8.0 and exactly the expected F32 `attn_q`/`attn_v` `lora_a`/`lora_b`
tensors. The receipt records every input and output SHA-256.

### Serving and request policy

Each adapter loads with `--lora-scaled PATH:0`, so its default scale is 0.
Every request names every adapter's scale: the active one at 1.0, all others
at 0.0.

The echoed `generation_settings.lora` must match the request. This proves only
what the server *parsed*, not what it applied: an unknown id would also echo
back. Applied state is covered by two other checks:

- At start-up, `/lora-adapters` must list exactly the profile's adapter paths
  at scale 0.
- The bitwise isolation checks below.

The pinned `--lora-init-without-apply` flag is not used. The start-up inventory
check showed that it leaves the server's default request scale at 1.0. A
request without a `lora` field would then apply every adapter.

llama.cpp scales an adapter by `scale × alpha / rank`. With rsLoRA excluded,
this equals PEFT's scaling at scale 1.0.

### Teacher-forced log-probabilities (method, inputs and error budget)

**Forced tokens.** Non-terminal target tokens are forced with a token-ID grammar
(`<[id]> ...`) and `n_probs: 1`. The pinned server applies a softmax over the
**full raw logit vector**. It reports the sampled (forced) token's own
probability from that full vector. Grammar and sampler masks act on a copy.
The value is therefore never truncated by top-k.

**Terminal EOS.** The pinned grammar sampler cannot force an end-of-generation
token: it admits EOG only on an empty grammar stack. A terminal EOS is
therefore forced by a second request on `prefix + body` with `n_probs: 1` and
`logit_bias: [[eos, 1e6]]`. The bias acts on the sampler's copy, so the reported
probability comes from the same raw-logit softmax and summation path as the
forced tokens.

**Method change after the freeze (disclosed).** The first qualification run
scored the terminal EOS from a full-vocabulary request (`n_probs` greater than
the vocabulary, about 14 MB of JSON). After review, it now uses the logit-bias
request above. No threshold changed.

The logit-bias request was checked at one position per tier, with the base and
with adapter A. It differs from the full-vocabulary path for the EOS by the
same amount as the plain `n_probs: 1` path differs for the top token
(−0.9×10⁻⁴ to −1.9×10⁻⁴ nats, equal to within 2×10⁻⁶). So it reports the
unbiased full-softmax probability, up to the shared normalizer bias below.

**Error budget.** The server's values are not exact to about 1e-7 nats, as an
earlier version of this section said. The server normalizes the softmax in
float32 over 151,936 terms:

- In the full-vocabulary response the probabilities sum to 1 + 3.6×10⁻⁴ to
  4.4×10⁻⁴ on the fixture. That is a log-sum of +3.6×10⁻⁴ to +4.4×10⁻⁴ nats.
  Independent review measured +4.9×10⁻⁴ to +5.2×10⁻⁴.
- The `n_probs: 1` path used for scoring sums in a different order. It
  differs from the full-vocabulary path by a constant −0.9×10⁻⁴ to −1.9×10⁻⁴
  nats on the fixture. Review measured −2.4×10⁻⁴ to −3.0×10⁻⁴.
- The scoring path is therefore biased by about +2.4×10⁻⁴ to +3.1×10⁻⁴ nats
  per token. This bias is position-dependent and common to every token at that
  position.
- Rounding of each float32 probability is at most about 1e-7 nats.

The bias is about 5% to 6% of the F32 mean tolerance (0.005) and below 0.1% of the
Q8_0 mean tolerance. Non-terminal positions are scored by single-token decode
over the f16 KV cache, as in serving. The terminal position is scored by
batched prefill.

**Split UTF-8 tokens.** The pinned server records a token's probability only
when the generated text does not end inside a multi-byte UTF-8 character. A
token that ends mid-character, such as the second-to-last byte token of 単 in
`日本語の単位`, therefore gets no entry. `parse_forced_scores` fails closed on
the count mismatch.

To keep real sequences from aborting the gate,
`utf8_dropped_positions` mechanically ports the server's `validate_utf8` over
the exact byte-level BPE bytes. `screen_fixed_sequences` applies it to the gate
inputs before scoring, and `teacher_forced` applies it again per request. A
sequence with such positions is rejected up front; it is never partially
scored.

On the pinned Qwen3 tokenizer, the unit symbols µ, ², ·, °C, Ω, ≤, ≈, √, ∑, λ, π,
→, ÷, ×, ∂, ℃, 𝑥, ⊕, 🙂, Å, ℏ and ∫ are not split. The six fixture sequences pass
the screen.

### Frozen thresholds and gates

The thresholds were committed in `7c9d3a6` before the first native-versus-GGUF
comparison. They have not been changed since.

| Constant | max abs Δlogprob | p99 | mean | decisive margin | min argmax agreement |
| --- | --- | --- | --- | --- | --- |
| `F32_SERVING_THRESHOLDS` | 0.02 | 0.01 | 0.005 | 0.05 | 0.95 |
| `Q8_0_SERVING_THRESHOLDS` | 0.5 | 0.25 | 0.05 | 1.0 | 0.95 |

- **F32 tier.** This tier checks conversion and LoRA application. The only
  residual error is the pinned f16 KV cache, kernel order and the normalizer
  bias above.
- **Q8_0 tier.** These thresholds are the intended real-weight gate.
- **Teacher-forced argmax.** Wherever the native top-1 minus top-2 margin is at
  least the decisive margin, the argmax must agree at every position.
- **p99.** This is a nearest-rank quantile. It differs from the maximum only
  when there are at least 100 scored tokens. With the fixture's 98 tokens it
  equals the maximum.
- **Free-running greedy.** The 32 tokens must be identical. A divergence is
  allowed only at a native near-tie.
- **Discriminating power.** Each adapter must move native scores by more than
  twice the max tolerance.
- **Isolation.** All of the following must be bitwise identical to a base-only
  server:
  - zero-scale requests;
  - requests without a `lora` field;
  - zero-scale greedy output.

  Repeated scoring of adapter A after B, and of B after A, must also be bitwise
  identical. The two adapters must differ.
- **Deadline.** `REASON_DEADLINE_GATE` is 1,792 tokens, 600 s, a 25 s prefill
  allowance and at least 3.2 adapter-applied decode tokens/s. The fixture uses
  the scaled `FIXTURE_DEADLINE_GATE`: 256 tokens, 10 s, 1 s and 32 tokens/s.
- **Prefill measurement.** Prefill is measured with a prompt at the frozen
  maximum `prompt_limit` of 2,048 tokens. For reference, the plan's longest
  pilot prompt is about 1,000 tokens. The longest forwarded training sequence
  is 2,544 tokens including its target.
- **Memory.** Peak RSS is the server's `VmHWM`.

**Measurement changes after the first comparison (disclosed):**

- Speed and serving RSS moved to a fresh serving process, because full-vocabulary
  responses had inflated scoring RSS.
- The deadline probe's prompt moved from the 46-token fixture prompt to the
  2,048-token maximum.
- The post-hoc diagnostics below were added.

None of these changed a threshold or the scoring of any non-terminal token.

### Tiny-fixture qualification (synthetic, 2026-12-16)

The fixture has the following parts:

- **Base model.** A fixed-seed (947) random Qwen3 model: 2 layers, hidden size
  64, 4 query heads and 2 KV heads of dimension 16, with tied embeddings and
  the full 151,936-token vocabulary. Only the pinned Qwen3 tokenizer files are
  reused.
- **Adapters.** Two PEFT LoRAs with the Reason contract and fixed-seed non-zero
  B matrices (std 0.5).
- **Sequences.** Six synthetic prompt/target pairs, 98 target tokens in total.
- **Base GGUFs.** The pinned `convert_hf_to_gguf.py` produced them, in F32 and
  Q8_0.

**Calibration.** The fixture was calibrated, on native outputs only, to an
initializer range of 0.2 and an embedding std of 0.5. That is about 10 times a
realistic scale (Qwen3 uses 0.02). It gives non-degenerate next-token
distributions and a large adapter effect. It also makes 8-bit weight and
activation quantization error unusually large. The fixture's Q8_0 tier was
therefore predictably uninformative about real Qwen3-1.7B Q8_0.

Results are after the terminal-EOS method change. They are reproducible: the
fixture, GGUF and adapter digests are identical to the first runs.

| Tier | Comparison | max | p99 | mean | argmax | verdict |
| --- | --- | --- | --- | --- | --- | --- |
| F32 | base | 0.0058 | 0.0058 | 0.0014 | 1.000 | pass |
| F32 | adapter A | 0.0050 | 0.0050 | 0.0012 | 1.000 | pass |
| F32 | adapter B | 0.0099 | 0.0099 | 0.0013 | 1.000 | pass |
| Q8_0 | base | 0.442 | 0.442 | 0.106 | 0.888 | **fail** |
| Q8_0 | adapter A | 0.369 | 0.369 | 0.095 | 0.939 | **fail** |
| Q8_0 | adapter B | 0.411 | 0.411 | 0.095 | 0.918 | **fail** |

The method change moved adapter means by at most 1×10⁻⁵. Max values and every
verdict are unchanged.

- **F32 tier.** It passes in full. Greedy output matches 32/32 for the base and
  both adapters. Every isolation check holds, and the adapters move native
  scores by up to 11.9 and 9.6 nats.
- **Q8_0 tier.** The mechanics pass: isolation, determinism, finiteness, no
  decisive-position disagreement, and greedy divergences only at native
  near-ties (at tokens 1, 25 and 8). The frozen equivalence thresholds fail on
  mean, p99 and agreement. These thresholds were not relaxed.

**Attribution of the Q8_0 failure (inference, not a finding).**

- The base-only comparison fails by about the same amount as the adapter
  comparisons. That *suggests* the drift is not specific to the LoRA path.
- The post-hoc adapter-minus-base delta diagnostic does **not** separate the two
  causes. Its error (mean 0.13, max 0.49–0.52) is larger than the raw error, so
  it is a non-result.
- A direct control was added after the first comparison and does not gate. It
  compares native FP32 + PEFT on base weights dequantized from the fixture Q8_0
  GGUF; the F32 GGUF round-trips the native weights exactly. The drift splits
  roughly evenly:

  | Comparison | Mean | Max |
  | --- | --- | --- |
  | Native FP32 vs native dequantized Q8_0 | 0.072–0.081 | 0.27–0.33 |
  | Native dequantized Q8_0 vs served Q8_0 | 0.063–0.066 | 0.26–0.32 |

  The first row is weight quantization alone. The second row includes CPU Q8_0
  activation quantization, the f16 KV cache and kernels. The magnitudes are
  similar for the base and both adapters. This is consistent with, but does not
  prove, a LoRA path that adds no disproportionate error.
- The fixture cannot show whether real Qwen3-1.7B Q8_0 meets the thresholds.

**Speed.** On a 2,048-token prompt with a 256-token cap and the adapter applied:

| Tier | Decode | Prefill | Wall |
| --- | --- | --- | --- |
| F32 | 174 tokens/s | 0.11 s | 1.58 s |
| Q8_0 | 481 tokens/s | 0.07 s | 0.61 s |

The scaled deadline gate passed.

**Peak RSS:**

| Tier | Serving | Scoring |
| --- | --- | --- |
| F32 | 113 MiB | 130 MiB |
| Q8_0 | 86 MiB | 103 MiB |

Scoring was 1.0–1.3 GiB under the earlier full-vocabulary terminal method. The
full-vocabulary normalizer diagnostic now runs after the RSS reading.

**Converter shim.** The pinned Qwen base converter imports `sentencepiece`
before falling back to BPE, and the pinned runtime lacks it. The fixture base
conversion therefore adds a fail-closed import shim. LoRA conversion does not
need it, and the real Q8_0 base is the pinned download.

Reproduce under the pinned model runtime. All outputs stay outside Git:

```bash
PYTHONPATH=.:src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= \
  <pinned-runtime-python> -m projects.reason.adapter_qualification \
  --llama-source <llama.cpp@0a59041a> --llama-binary <pinned llama-server> \
  --tokenizer-directory <pinned Qwen3-1.7B snapshot> --workdir <new dir outside Git>
```

The opt-in integration test runs the same qualification. It pins a SHA-256 of
the equivalence, isolation and greedy sections, so drift in either direction
fails it:

```bash
DYNAMISLM_REASON_RUNTIME=<pinned-runtime-python> DYNAMISLM_LLAMA_SOURCE=<source> \
  DYNAMISLM_LLAMA_BINARY=<llama-server> DYNAMISLM_QWEN_TOKENIZER=<snapshot> \
  uv run pytest -q tests/test_res947_adapter_serving.py -k end_to_end
```

The other tests in that file are unit tests. They run in CI without llama.cpp.

### Sequence plan for the real gate (recorded before any real run)

The real gate scores each trained arm on fixed public sequences. Before the run,
they are registered by token-ID digest and pass `screen_fixed_sequences`.

- **Token count.** The total is at least 1,000 target tokens per arm, so the
  nearest-rank p99 excludes the 10 largest deviations and differs from the
  maximum. At least 100 tokens are needed for any difference.
- **Content.** The sequences are the public C04 derivations' direct prompts
  with each arm's own target representation, in registered order. Arms short
  of 1,000 tokens add further public derivations, never development or
  qualification items.
- **Thresholds.** No threshold changes.

### Still required before free generation (not authorized here)

- Convert each trained arm's adapter against the pinned Qwen3-1.7B config.
- Run the Q8_0 tier with native FP32 + PEFT on the registered sequences.
- Measure the adapter-applied rate and the prefill at 2,048 prompt tokens.
- Run a full 1,792-token capped run against `REASON_DEADLINE_GATE`.
- Record real serving RSS.

If any frozen gate fails, the design's stopping rule applies: no free generation
on the accelerated runtime for that arm.

## RES-947 pilot execution driver

`pilot_run.py` drives the owner-authorized six-arm pilot: frozen plan
`46c19823…`, curriculum `reason-c12-pilot/1.0.0`, pinned native Qwen3-1.7B,
four CPU threads and a monitored 14 GiB process tree. `pilot_run_backend.py`
holds the real-weight calls. `pilot_analysis.py` scores and reports. The unit
tests use fake backends only; this PR runs no weights, training or inference.

### Stages

1. **Preflight**, on every invocation. It checks the following:
   - the pinned runtime, snapshot, Q8_0 GGUF, `llama-server` and llama.cpp
     source;
   - the plan digest, recomputed with the pinned tokenizer;
   - the custodian's reserve-isolation PASS, which must have every check true
     and `independent_custody: false`;
   - the five pilot TRAIN shards against the plan's corpus digests;
   - a clean code checkout.

   It also registers the gate sequences by token-ID digest. These are the 12
   public C04 derivations, in each arm's representation. Every trained arm
   needs at least 1,000 target tokens, and an arm short of that fails closed.
2. **Train** B, C, D, E and F serially through `sft.train_pilot`: singleton
   schedule, one epoch, 128 updates. Each arm has a six-hour ceiling on its
   cumulative training wall time, interrupted sessions included. An
   interrupted arm resumes from its last checkpoint with the time it has
   left. An arm that reaches the ceiling, or fails deterministically on a
   non-finite update, is recorded as unavailable. It is never extended.
3. **Convert** each completed adapter with `convert_adapter`.
4. **Gate**: the Phase 5 flow on real weights, using `Q8_0_SERVING_THRESHOLDS`
   and `REASON_DEADLINE_GATE` unchanged. It checks equivalence, discriminating
   power, isolation, greedy agreement and repeatability, finiteness and the
   1,792-token deadline probe. Every adapter is loaded at scale 0 in one
   profile. Arm A is gated on the base path. An arm that fails gets no
   accelerated free generation and is recorded as such. No other runtime is
   substituted.
5. **Generate** on the gated profile: greedy, 1,792-token cap, 600 s per case,
   at most 480 generations in total. A deadline is recorded and the server is
   restarted. A capped response is recorded as truncated.
6. **Analyze**: deterministic JSON and Markdown. If D or B is unavailable, the
   primary contrast is reported as unevaluable.

### Ledger and resume

The run directory is private (0700) and outside Git. Only the parent process
writes `ledger.jsonl`. It is append-only, fsynced and hash-chained: every line
names the SHA-256 of the line before it, and a broken or torn chain is refused.

- **Binding.** The first record binds the following, and any later mismatch
  refuses to resume:
  - the plan, curriculum and limits;
  - the code commit and runtime;
  - the artifact, shard, isolation-evidence and gate-sequence digests.
- **Workers.** Each heavy stage runs as a child worker. The worker publishes
  immutable outputs, which the parent verifies by digest before recording
  them. Every recorded checkpoint, adapter, gate result and generation is
  re-verified on each start.
- **Restart.** The driver does the following:
  1. It kills processes left by an interrupted session. It only does this on
     the same boot, and only for pilot workers and `llama-server`.
  2. It closes that session with accounting from its last heartbeat (a lower
     bound).
  3. It ingests any finished outputs and skips completed work.
- **Resume.** Training resumes from the last recorded checkpoint. Generation
  resumes per case; a completed case is never generated again.

### Memory budget

`MonitoredLauncher` reuses the supervision rule of the earlier RES-947 native
runs. It samples every process in the worker's session every 0.15 s, which
includes the `llama-server` children. It kills the whole session if any of
these occurs:

- process-tree RSS reaches 13.5 GiB (a margin below the 14 GiB budget);
- any process in the tree uses swap;
- host `MemAvailable` falls below 2 GiB;
- the hard deadline passes.

The outcome, peak RSS, wall and CPU seconds are recorded per session and
accumulated in the report. This is ordinary process supervision, not
kernel-enforced isolation.

### Analysis

The report contains:

- per-arm primary and co-primary outcomes;
- worked scientific correctness and C08 dimensions;
- endpoint and claim outcomes, over-claims and missed refusals;
- structural, numerical and family strata;
- protocol compliance, truncation and deadlines;
- family-level paired contrasts, with the exact sign test and the descriptive
  bootstrap;
- training loss, token ratios, memory and costs;
- representative derivations, chosen as the lowest `sha256("<arm>/<case>")`.

The frozen stopping rules are applied mechanically. The plan does not fix how
"improves at family level" is read. The report therefore gives the scaling rule
under two readings, the point estimate and the sign test at 0.05, and selects
neither.

The interpretation section lists descriptive indicators for each explanation:

- strict-parse versus correctness gains;
- training-only values and verbatim training targets;
- the dominant claim patterns;
- endpoint versus claim correctness, and correctness by length;
- held-out and compositional strata.

It asserts no explanation.

### Historical CPU command

The historical command used the pinned CPU runtime. The RES-947 execution plan uses Colab CUDA.

```bash
PYTHONPATH=.:src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= \
  <pinned-runtime-python> -m projects.reason.pilot_run run \
  --run-dir <new private dir outside Git> --snapshot <pinned Qwen3-1.7B snapshot> \
  --gguf <pinned Qwen3-1.7B-Q8_0.gguf> --llama-source <llama.cpp@0a59041a> \
  --llama-binary <pinned llama-server> --isolation-evidence <custodian PASS JSON>
```

The exit status is:

- 0: the report is written;
- 3: the run halted and is resumable (run the same command again);
- 1: the run was refused (a binding, digest or evidence mismatch).

Run `uv run pytest -q tests/test_res947_pilot_run.py` for the fake-backend
tests.


### Colab CUDA execution

Use the private RES-947 notebook with a free GPU runtime, one active runtime
per run directory, and Python 3.12. Its reviewed Git commit, CUDA and driver
versions, GPU model, precision, environment, frozen plan, public byte digests,
custodian outcome, and grant digests bind the run. Resume on hardware with the
same recorded profile and keep the Drive run directory intact.

The notebook runs a three-update CUDA fixture and verifies an interrupted run
against an uninterrupted run, including the optimizer, scheduler, scaler and RNG.
It then downloads the exact Qwen3-1.7B snapshot and verifies every artifact.
The real-model calibration runs a public C04 bounded length probe and uses the
first two registered updates per trained arm, which count toward 128. A fresh
process verifies that each calibration checkpoint can be reopened at cursor two.
The ledger retains the time and memory measurements and projected workload.

CUDA admits only the five reviewed original synthetic C12 TRAIN shards by
rebuilding and auditing each shard and comparing it against its frozen digest.
Optional `--grants` supplies one live RES-416 grant per trained arm for the same
exact bytes. For the public exploratory CUDA run, omit `--isolation-evidence`
to record reserve isolation as unverified. A supplied receipt must verify against
the same revision. The seed, commitment key and reserve stay under private custody.
Confirmatory RES-946 qualification still requires its custody evidence.

Use `python -m projects.reason.pilot_run run --help` for the CLI. Select
`--device cuda` to use native GPU evaluation. Providing all three pinned GGUF,
llama.cpp source and llama-server assets also tests the fixed quantized gate.
Only a fully qualifying common quantized profile is selected. The native
profile requires exact repeated scores and greedy output after reload,
demonstrable adapter application, and calibrated timing. The report gives
development teacher-forced loss on common typed-answer and worked targets.

## Native verification on public synthetic problems

`uv run python -m projects.reason native` checks the visible user question and native
reply locally. It accepts no case ID, reference, rubric, model or tool program.
Omit `--complete` for interrupted or uncertain delivery. The response stays
unverified. Supply `--complete` only with a confirmed native stop. Verification
leaves the original answer unchanged. `--repair` opts into a bounded replacement
of a single displayed number. The original reply remains in the receipt.

```bash
q='Mira, trial 3: mass 48 kg, net vertical impulse 162 N·s from rest. Find the final vertical velocity (upward positive).'
a='For Mira, trial 3, the final vertical velocity is 162 N·s / 48 kg = 3.725 m/s. The motion is upward.'
out=$(mktemp -d)
uv run python -m projects.reason native "$q" "$a" --complete
uv run python -m projects.reason native "$q" "$a" --complete --repair --receipt "$out/receipt.json"
uv run python -m projects.reason native "$q" "$a" --complete --repair --replay "$out/receipt.json"
uv run python -m projects.reason native "$q" "${a/3.725/3.375}" --complete --repair
uv run python -m projects.reason native "$q" "${a/\/ 48/× 48}" --complete --repair
uv run python -m projects.reason native "$q" "${a/3.725/-3.725}" --complete --repair
uv run python -m projects.reason native "$q" "${a/48 kg/48 N}" --complete --repair
uv run python -m projects.reason native "$q" "${a/trial 3/trial 4}" --complete --repair
q='Otto, trial 8: force sensor reads 940 N with a known additive offset of 35 N. Calculate the corrected force.'
a='For Otto, trial 8, the corrected force is 940 N - 35 N = 915 N.'
uv run python -m projects.reason native "$q" "$a" --complete --repair
uv run python -m projects.reason native "${q/known/unknown}" "$a" --complete --repair
uv run python -m projects.reason native "$q" "$a The intervention worked." --complete --repair
```

The two positive examples yield 3.375 m/s and 905 N. A correct answer is
retained. Method, sign, unit, trial, missing-offset and unsupported-claim
mutations all preserve the raw text with a diagnostic. Receipt publication is
immutable. Replaying with a changed input, mode or byte fails. Keep receipts
private and outside Git.

The API is `projects.reason.native_response.verify(question, reply, complete=True,
repair=False)`. Its `answer`, `raw`, `endpoint`, `claim`, `reason` and `changed`
fields distinguish the delivered text from its assessment. `serialize` returns
sorted UTF-8 JSON with one trailing newline. `replay` takes the same arguments
plus `raw=receipt_bytes`. It recomputes every field, including SHA-256 bindings,
the C06 request and provenance, original decimal and exact rational result.

Only the two explicit single-trial constructions above support whole-answer
verification. They require a single named subject, trial, matching operands
and units, a positive mass and net impulse from rest or a known additive
sensor offset. A stated vertical direction must follow from the signed result.
A sign or zero change, an inexact decimal, another assertion or an unresolved
dependency blocks the edit. General prose can receive local arithmetic flags
and some trial-bound force calculations. Those checks do not certify the
endpoint, a measurement, a group comparison or any causal claim. See the
[retrospective and CPU replay](../../docs/research/RES-948-NATIVE-VERIFICATION.md).

## Scientific decision learning

The [RES-965 report](../../docs/research/RES-965-SCIENTIFIC-DECISIONS.md)
records both native samples, the short decision diagnostic, experimental
limits and the proposed supervised comparison. The one-shot inference
authorization has been spent. These commands use CPU only. They require the
retained owner-local synthetic package to replay the observed results.
The corpus compiler itself needs just the pinned tokenizer files.

```bash
set -eu
evidence="$HOME/.local/share/dynamislm-evidence/RES-965/v1"
plan=4a96531fac3f87bf2ed9a22a1618ee8017cd21b25a0bb44769cd8c2488cf3b28
out=$(mktemp -d)
(cd "$evidence" && echo '0748b9ad467aaf65ad17bac0a0205e699fc926a87da7dfb2ac43ac20b7778e4c  SHA256SUMS' | sha256sum --check - && sha256sum --check --quiet SHA256SUMS)
cp -R "$evidence/exploration" "$out/run"
uv run python -m projects.reason.decision_probe replay "$plan" --root "$out/run"
uv run python -m projects.reason.decision_evaluation "$plan" --root "$out/run" --review "$evidence/reviews.json" > "$out/result.json"
cmp "$out/result.json" "$evidence/result.json"
uv run --group tokenizer-check python -m projects.reason.decision_training "$out/corpus" "$evidence/tokenizer"
diff --recursive --brief "$evidence/training" "$out/corpus"
```

`decision_cases.probe()` supplies 12 public scientific contrasts.
`Decision.visible()` projects the ordinary question and
`Decision.visible(focused=True)` projects its short diagnostic.
The decision evaluator requires bound visible review evidence. Omitting the
review argument produces an ungraded inventory. Keep output and training
artifacts outside Git. `decision_training.prepare` creates a proposal and an
admission request. Neither permits training. `decision_comparison.disposition`
takes reviewed full-answer A and C grades and checks the frozen progression
criteria. A missing arm or case blocks the comparison.

The [RES-967 report](../../docs/research/RES-967-EVIDENCE-CONDITIONED-ADAPTER.md) records the one adapter
trained from that proposal. It failed the registered screen, so the comparison was not run.
