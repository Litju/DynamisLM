# RES-901 Lean observation binding pilot

RES-833 adds a finite operation projection check. `OperationProjection.lean` proves operation
derivability over 11 registered analysis classes plus `NONE` at every selected count from 0
through 16. The Python projection parses a native V3 action, normalizes set order and reconstructs
the omitted operation. Reconstruction requires visible references and a coherent class and
operation. An identifiable unavailable class retains its support and claims with operation `NONE`.
Class `NONE` requires empty support and claims. The Lean theorem links reconstruction to the
existing ordered-selection count. Scientific applicability and runtime authorization have
their own checks.

Run the opt-in CPU checks from the repository root:

```bash
(cd formal && lake build operation_check binding_check)
uv run python formal/res833_operation_conformance.py
uv run python formal/res901_observation_binding_conformance.py
```

To check a generated pilot or corpus, pass its `*.audit.jsonl` files to the RES-833 driver.
The driver compares decoded deployed messages and target projections with both Lean checkers.

**LIMITED adoption.** Keep Lean available as an optional research tool for discrete contracts and exact mathematical identities. The kernel checks the entire modeled alias and selection relation for every admitted input. The Python conformance run checks actual request rendering and admission on a finite set of cases. Production requests, scientific authority, and existing release and A1 gates continue to use the Python implementation.

## Contract and proof scope

| Python behavior | Lean evidence |
| --- | --- |
| V3 gives raw observation objects without preassigned IDs the one-based aliases `observation-1` through `observation-N`, in request order, for 0–16 rows. | `binding_at`, `binding_rows`, `binding_inventory`, `inventory_unique` and `reference_bijection` establish order, exact payload and ID correspondence, uniqueness, and a single source position per visible alias. |
| A03 validates the proposal against all 16 aliases, then tests membership in the bound request. Duplicate aliases, malformed aliases, aliases outside 1–16, and lists longer than 16 are invalid proposals. An in-range alias absent from this request is unresolved. The empty list parses successfully. | `parse_success_iff` characterizes acceptance. It operates on a list of strings already extracted from a proposal. The executable also rejects non-list and non-string reference inputs. |
| A03 resolves a nonempty parsed selection to its original entries and returns those entries in canonical source order, regardless of proposal order. | `resolve_success_iff`, `resolve_selected_iff`, `resolve_binding_identity`, `resolve_source_order`, `resolve_cardinality` and `resolve_rejects_invalid` establish exact membership and position binding, source-order preservation, one result per alias, the bounds, and failure for invalid, unknown or empty selections. |

The proof treats the host-provided list and its order as inputs. The Python bound source requires at least two entries in canonical order when present, with unique scientific observation identities. No source yields zero entries. The raw V3 renderer also allows one row. The statistical support builder uses the same canonical order for a valid source and can separately fail provenance checks. Within the alias layer, the identity of a row is its source position even when two visible payloads are identical. Theorems quantify over arbitrary row payloads. The finite proof of alias injectivity checks every pair of positions in the actual 16-row bound using kernel reduction with `decide`.

The checker receives decoded observation arrays from actual renderer user messages. Its JSON adapter compares the complete tagged rows, including their order and payloads, and runs the formal reference functions. The proof boundary starts after request shape, action framing and JSON decoding. Python remains responsible for reserved keys, byte limits, action fields, JSON strictness and authenticated provenance. The resolver theorem models the parse-then-resolve path. A direct call to Python `BoundRequest.resolve` with a manually constructed proposal can deduplicate duplicate aliases because that method assumes a parsed proposal.

The original A1 v1 renderer takes an untagged operational request and writes canonical user JSON with zero observation IDs. The v2 renderer from PR #76 calls `v3.user_message` and produces the complete inventory. The driver exercises the v1 source from the clean base and runs the v2 renderer and its imports from a temporary source archive of the immutable comparison commit `c54292f1faf2acd6447208fcc036b327e018afb3`. This keeps the pilot independent of the experiment branch.

## Reproduce the pilot

Use Python 3.12 and uv for the existing Python project. Install elan from the official installer if needed and inspect the downloaded script before running it. Use the explicit release for the pilot.

```bash
curl -fsSL https://elan.lean-lang.org/elan-init.sh -o /tmp/elan-init.sh
less /tmp/elan-init.sh
sh /tmp/elan-init.sh -y --default-toolchain none
export PATH="$HOME/.elan/bin:$PATH"
elan toolchain install leanprover/lean4:v4.36.0
elan --version
elan show
elan toolchain list
lean +leanprover/lean4:v4.36.0 --version
lake +leanprover/lean4:v4.36.0 --version
```

Run the build and conformance checks from the repository root.

```bash
uv sync --frozen
git fetch origin c54292f1faf2acd6447208fcc036b327e018afb3
(cd formal && lake build && lake build binding_check)
uv run python formal/res901_observation_binding_conformance.py
```

Audit the transitive axioms and recheck imported Lean modules with trust level zero.

```bash
cd formal
audit=$(mktemp /tmp/res901-axioms.XXXXXX.lean)
trap 'unlink "$audit"' EXIT
{
  printf 'import DynamisLM\nopen DynamisLM.ObservationBinding\n'
  awk '/^theorem / {print "#print axioms " $2}' DynamisLM/ObservationBinding.lean
} > "$audit"
lake env lean -t0 -DwarningAsError=true "$audit"
```

The 15 public theorems reported dependencies drawn from `propext`, `Quot.sound`, and `Classical.choice`, all standard Lean axioms. The proofs use kernel-checked terms. The source was inspected for proof admissions, custom axioms and native decision shortcuts. The optional compiled executable supplies conformance evidence. Its native output is outside the proof trust base.

## Maintenance and cleanup

- Keep `formal/lean-toolchain` pinned to Lean 4.36.0 and keep the project on core/Std. Preserve the qualified elan installation, shared Mathlib checkout and compiled dependencies under `~/.local/share/dynamislm-res901/`, and download cache under `~/.cache/mathlib` across worktree cleanup. Review a pin or contract change with the proof build, trust-level-zero axiom audit and 80-case Python correspondence run above.
- Keep Lean MCP registrations in an enduring checkout that contains `formal/`. Use that checkout’s own `formal/` path in the ignored Claude `.mcp.json` and Codex `.codex/config.toml`. Retain the project-scoped tool restrictions below and keep the Lean skill installed at user scope. Verify the registration in each harness from the enduring checkout before removing a temporary worktree.
- Use `git worktree list` and inspect tracked, untracked and ignored files before removal. `formal/.lake/` and `formal/__pycache__/` are regenerable within that worktree. Preserve any unique local configuration or evidence first. Keep active mission worktrees and shared caches during routine cleanup.

[Official Lean installation](https://lean-lang.org/install/) · [elan](https://github.com/leanprover/elan) · [Lean 4.36.0](https://github.com/leanprover/lean4/releases/tag/v4.36.0)

## Qualification on WSL

Observed on Ubuntu 24.04.3 LTS, kernel `6.18.33.2-microsoft-standard-WSL2`, x86-64. Existing tools include system ripgrep 14.1.0, Codex-bundled ripgrep 15.2.0, Git 2.43.0, curl 8.5.0 and uv 0.12.2. The Lean 4.36.0 release reports commit `611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9`. Std ships with that exact toolchain. The pilot's Lake manifest has zero external dependencies.

| Tool | Verified version |
| --- | --- |
| elan | `4.4.0 (3cc76985a 2026-11-18)` |
| Lean, Std and Lean language server | `4.36.0` |
| Lake | `5.0.0-src+611c117` |
| Mathlib | `v4.36.0` at `fc4f59e577feb1a4956671bc04ac18aaaf8cd842` |
| lean-lsp-mcp | `0.33.0`, installed as a pinned uv tool |
| Claude Code and Codex CLI | `2.1.332` and `0.172.0` |

`elan show` selected `leanprover/lean4:v4.36.0` from the project's toolchain file. `elan toolchain list` reported that release. The pin also serves as the local default on this previously unconfigured host. Login and interactive non-login Bash both resolve Lean from `~/.elan/bin`.

The positive probe imported Std and proved `theorem add_zero_example (n : Nat) : n + 0 = n := by simp`. The negative probe attempted `theorem false_example : (0 : Nat) = 1 := by rfl`.

```text
'add_zero_example' depends on axioms: [propext]
Negative.lean:4:2: error: Tactic `rfl` failed: The left-hand side
  0
is not definitionally equal to the right-hand side
  1

⊢ 0 = 1
negative_exit=1
```

Mathlib's `lean-toolchain` pins the same Lean release. The initial full cache transfer stalled. A targeted fetch qualified `Mathlib.Data.Nat.Basic`, and the retry completed the full cache. A final `lake exe cache get` found 9,016 artifacts already decompressed. The separate downstream `Qualification` library built with 348 jobs using the pinned clone.

```text
Build completed successfully (348 jobs).
'_private.Qualification.0.smoke_mathlib' does not depend on any axioms
'_private.FullMathlibSmoke.0.smoke_full_mathlib' depends on axioms: [propext, Classical.choice, Quot.sound]
```

The full-cache probe used `import Mathlib` and proved `(13 : ℚ) / 4 < 4` with `norm_num`. The clone and downstream package are under `~/.local/share/dynamislm-res901/`. The following commands populate the upstream cache.

```bash
git clone --depth 1 --branch v4.36.0 https://github.com/leanprover-community/mathlib4.git mathlib4
cd mathlib4
git rev-parse HEAD
cat lean-toolchain
lake exe cache get
lake build Mathlib.Data.Nat.Basic
```

The downstream `smoke/lakefile.toml` uses `[[require]]` with `name = "mathlib"` and `path = "../mathlib4"`. Its default `Qualification` library imports `Mathlib.Data.Nat.Basic` and `Std`, and proves commutativity with `Nat.add_comm`. Run `lake update` and `lake build` there to exercise the downstream cached dependency path. Use the cached aggregate import when needed. The verified host used about 3.1 GiB for the Lean release and 7.3 GiB for the Mathlib checkout and compiled dependencies.

VS Code 1.139.1 with Remote WSL reports `leanprover.lean4@0.0.243` in the Ubuntu remote. The official extension installed its TOML dependency in the same remote.

[Mathlib revision](https://github.com/leanprover-community/mathlib4/tree/fc4f59e577feb1a4956671bc04ac18aaaf8cd842) · [VS Code WSL](https://code.visualstudio.com/docs/remote/wsl) · [Official Lean extension](https://marketplace.visualstudio.com/items?itemName=leanprover.lean4)

### Coding agents

During the pilot, Claude Code reported `Scope: Project config` and `Status: ✔ Connected` for the stdio `lean-lsp` server in the RES-901 worktree. The RES-832 checkout had no registration at that time. Codex reported the server enabled using the mission worktree's `.codex/config.toml`. Both configurations pointed at that worktree's `formal/` directory. Claude's `.mcp.json` and Codex's configuration remain local files under Git exclusion.

Start a fresh Codex session in the worktree to expose the new MCP tools and Lean skill. Claude loads the project registration in a fresh session. The stdio protocol was tested directly with the configured server process. The recorded calls returned zero diagnostics for the valid proof file, an error at line 2 for an intentional bad type, the goal at `decide`, the signature and docstring for `alias`, a local discovery result for `alias_injective_in_v3`, and standard-only proof validation for four parser/resolution theorems.

Reproduce the package and Claude project registration from the root of the checkout where you will use Lean.

```bash
uv tool install --from lean-lsp-mcp==0.33.0 lean-lsp-mcp
claude mcp add --scope project --transport stdio lean-lsp -- "$(command -v lean-lsp-mcp)" \
  --lean-project-path "$PWD/formal" \
  --disable-tools lean_run_code,lean_multi_attempt,lean_profile_proof,lean_build,lean_leansearch,lean_leanfinder,lean_hammer_premise,lean_loogle
claude mcp get lean-lsp
```

Codex's `lean4@lean4-skills` v4.12.0 plugin is installed and enabled. The upstream instructions and lifecycle hooks were reviewed. The plugin uses the host's permission policy. The MCP configuration exposes inspection and proof verification and disables tools for arbitrary snippets, project builds and external search. A separate local-only MCP session on the Mathlib checkout verified Loogle search. With `LEAN_LOOGLE_LOCAL_ONLY=true`, `LEAN_LOOGLE_MODULE=Mathlib.Data.Nat.Basic` and `--loogle-local`, the server found `Nat.pow_left_injective` in that module. Local source search also found `Nat.cast_add` in `Mathlib/Data/Nat/Cast/Defs.lean`.

[lean-lsp-mcp](https://github.com/oOo0oOo/lean-lsp-mcp) · [Lean 4 theorem-proving skill](https://github.com/cameronfreer/lean4-skills)

### Python correspondence

```text
{"cases":80,"historical":{"a1-v1":{"inventory_matches":false,"rows":3,"visible_ids":0},"a1-v2":{"inventory_matches":true,"rows":3,"visible_ids":3}},"parse":{"invalid_proposal":21,"invalid_request":3,"ok":40,"unresolved":16},"python_oracle":{"invalid_request":3,"parse_rejected":36,"projection_only":4,"resolve_rejected":3,"resolve_success":34},"status":"PASS"}
```

The generated matrix covers every bound size from 2 through 16 with reversed all-row and alternating subsets, duplicate references and unknown references. Additional cases exercise empty source/selection, a one-row projection, identical payloads, malformed shape and alias syntax, over-limit lists, and visible IDs or payloads corrupted independently of the host parser. The driver ran `BoundRequest.resolve` successfully 34 times and observed three explicit rejections. Its four projection-only cases use the Python V3 utilities where an A03 bound source is unnecessary or unavailable.

Two independent workers compared the theorem statements to the Python paths. They confirmed that A03 accepts empty references at parse time and rejects them at resolution time, and that scientific support construction remains outside the formal model. Fresh and repeated Lake builds succeeded. The optional checker and audit use local CPU.

## Adoption and cost

Python types describe the admissible data shape and the existing runtime validators enforce it. Python unit or property tests can catch the v1 defect and provide direct evidence about Python at low cost. Lean adds a checked universal argument for the modeled relation, including exact cardinality and composition of parsing, alias membership and ordered selection. It duplicates that narrow relation across two languages. Maintain the pin and rerun the differential driver whenever the Python contract changes. Keep Mathlib in a separate workspace to avoid adding its cache and update cost to the core pilot.

| Research area | Candidate use |
| --- | --- |
| DynamisLM-Action and RES-426 | Prove soundness of small deterministic verifiers for action references, finite schema decisions and refusal conditions. Exercise the deployed implementation with conformance tests. |
| DynamisLM-Science | Prove algebraic or dimensional invariants for a registered operation. Retain scientific authority for provenance, empirical applicability, comparability, uncertainty and numerical validation. |
| DynamisLM-Reason and formal supervision | Use small reviewed theorem tasks with fixed statements, provenance and held-out theorem families. Kernel-check proof candidates before using them as supervision. |
| Lean-verified SFT, search and conditional RLVR | Check theorem statement, imports and axiom dependencies along with proof acceptance. Run untrusted candidates in a constrained environment with time and resource limits. This pilot conducted no such training or search campaign. |

The next candidate, aligned with RES-69, is signed longitudinal change under a positive affine unit conversion. For exact rational quantities of an identical dimension, prove that applying the same conversion to baseline and follow-up scales `followup − baseline` by the positive scale and cancels the offset. This would preserve sign and zero. Bind operand roles, metric identity, order, dimension and valid conversion explicitly, then compare finite Python examples against the exact model. Empirical uncertainty and floating-point tolerance require their own evidence.

[RES-69 longitudinal operation scope](https://linear.app/alignerr-cmj/issue/RES-69/p3f-longitudinal-reliability-measurement-error-uncertainty-and-within) · [RES-426 deterministic verifiers](https://linear.app/alignerr-cmj/issue/RES-426/p9-r1-deterministic-verifier-library-and-reasoning-generators)
