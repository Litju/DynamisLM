# RES-945 Reason V1 implementation readiness

**Engineering decision: GO for the existing public development pipeline.**
The qualified implementation is the C01–C09 tree at
0c38c8da2ec2f1c9244f7bfe57d9e330a21aa6cc. This decision supports asking the
owner to authorize RES-934. The proposed study still requires that separate
owner decision and a passing engineering smoke on the execution host.
The experimental authorization field records the owner approval reference
supplied by the operator. The runtime enforces the model artifacts and profile.
Production training continues to require live RES-416 admission.

## Observed qualification evidence

- **Scientific contracts and scoring.** The public census contains 24 cases in
  six independent clusters. All 28 authored derivations received independent
  verification receipts and passed joint worked correctness. The corresponding
  answer-only projections passed final-answer correctness and left worked
  reasoning unobserved. The Reason suite challenges units, grounding,
  applicability, reference provenance, omissions, unsupported claims, refusal,
  truncation, and oracle and autonomous tool attribution.
- **CLI and ledger.** A new scripted experiment on the clean qualified tree
  returned 20 terminal slots and 20 charged generation dispatches, with
  20,503 prompt and 12,919 output tokens. Its 15 model-arm fixture outputs
  yielded 9 verified and 6 refusal outcomes. Five deterministic controls
  retained their own treatment. The verifier and session ceiling checks
  passed. The score and replay commands returned the same digest.
  The hard-stop fixture separately checks that an unresolved dispatch
  stays charged, both time and token reservations are immutable, and
  recovery neither drops nor repeats the slot. Additional fixtures reject
  interrupted prompt or receipt drift, measured overruns at scoring,
  invalid session time edits, and concurrent writers.
- **Supervision and admission.** Two public C04 CLI builds with the exact
  SmolLM3 tokenizer reproduced all nine files byte for byte. Both builds
  contained train and development only. The committed isolation tests use
  public fixtures and check split, source, and derivation lineage. The
  production training command returned EVIDENCE_REQUIRED with a public
  shard and empty grant before the model load. Three separately run
  CPU-only tiny random Qwen3 tests exercised both supervision arms, target
  masking, exact optimizer resume, and a CLI optimizer update.
- **Root QA.** Root discovery, Ruff, mypy, repository policy, and the
  existing hosted partition cover the same Reason modules. The full local
  and exact-head hosted QA results and independent review disposition are
  recorded on the RES-945 PR.

| Reproducible artifact | SHA-256 |
| --- | --- |
| Scripted experiment manifest | b7f5a9654e016a7d4565a8e0517b60d0134ffb85bde1beda220f4a399ed81c3b |
| Scripted verification receipt from this run | ae863af4cdf646d7d25a6e29dde61d4d63101c3aee14650c9fc8a3f58eb3ba34 |
| Scripted scores and replay from this run | 31cb60616774d4aa42c2a5e7204e4df277abcfbfd439983fec2f18a94be6e4b3 |
| Public C04 report | 54c2146b2e15e0f7f807d93a37a1187c476553e02de4cafa20a163384e8ebbb2 |
| Public C04 train manifest | e5b708c9c8b0eb4628409f286b6ff377a15e9155ccb5f517435e2703d6e08602 |
| Public C04 development manifest | 15fe04dc4f6ae3c160febee72cc4112f5aaec283390fbabb3dd0e7a255b45be9 |

Scripted verification and score artifacts bind each run's measured elapsed
times. Replay of the retained ledger is byte-exact. The cited corpus and
scripted artifacts remain local outside Git.

## Serving profile and separate native initialization

The retained Q8_0 serving weights and llama-server binary matched the C05
file pins. The pinned CPython 3.13.13 runtime passed its compiler and package
identity checks, and the native tokenizer loaded offline with the expected
chat template, padding, and EOS IDs. The previously accepted C05 capacity
receipt recorded 2,024 prompt tokens, 1,792 generated tokens, 312.06 seconds
total, and 6.3071 decode tokens per second. Its retained SHA-256 is
e1966fb45c070b58922f85e4ed09faada16962b9c6022135bc1f5dead79a375d.
C10 used byte verification, tokenizer execution, and the retained engineering
timing evidence. Model parameters remained on disk.

| Identity | Pin |
| --- | --- |
| CPU serving profile | sha256:d51e18a8df132c470eab739463fbffced394a1692139e2a2d4b820e5686a6192 |
| Qwen3-1.7B Q8_0 serving weights | sha256:061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a |
| llama-server executable | sha256:2ebf8f5541a5ba931e5c45cfac1ffc81b992bf98a8af556b4a259a98979a7941 |
| Native profile | sha256:559a3ca302973260045b0509b1588059284340a4aaabb00f2cb3e6f50e32ec8e |
| Native Qwen3-1.7B candidate and file inventory | sha256:477f2503b004c7814f0447a04c4121f87bc0b4150e48ab694d74368da716cec3 |

All eight native files matched their pins. The safetensors headers and shard
index bound 311 BF16 tensors with 28 weights for each of the four attention
projection types. Encoding the ten public train and development pairs
through the native tokenizer reproduced train maxima of 1,070 prompt,
400 answer-only, and 1,184 worked tokens. Development maxima were 731,
296, and 794. The comparison checks artifact and token identities. The
native training initialization and the Q8_0 serving weights have separate
identities and require separate execution authority.

## Exact RES-934 owner proposal

Authorize the [frozen proposal shape](RES-934-PROPOSED-PLAN.json) conditionally
on the post-authorization smoke below. Its approval field is empty until
the owner supplies a reference. The panel uses the seven C02 anchors in
four independent clusters. The first session covers forward mechanics,
both inverse-excitation cases, and longitudinal mechanics. The second
covers the three matched longitudinal evidence conditions. All three
treatments see the same seven cases. The public pool has another two
C04 clusters and the C02 numerical substitutions. Neither numerical
substitution adds an independent cluster.

Use worked joint scientific correctness as the primary direct-versus-assisted
outcome. Keep conventional calculation and the shared endpoint and claim
metrics in the paired reports. Autonomous assistance chooses its own request
from visible task inputs. The theoretical maximum is 21 evaluation generation
dispatches plus two separate engineering smoke completions. The proposal uses
a maximum of one generation per direct case, two per assisted case, one
autonomous tool turn, and two 3,000-second evaluation sessions. There is room
for smoke, harness bookkeeping, and verification/replay inside 7,200 seconds.
The command timeouts including their kill grace periods reserve 7,050 seconds.
Tokenizer checks on this panel measured maxima of 1,070 direct-prefix tokens,
1,192 autonomous first-prefix tokens, 1,242 after a single scripted tool
response, and 1,184 worked-target tokens. The follow-up count describes the
scripted request. Actual autonomous prompts remain subject to the pinned limits.
These four clusters support development diagnostics and cluster-level
comparison. They provide limited precision and carry public exposure.

Run from the clean, accepted RES-934 mission checkout after owner approval.
Set the following inputs to their verified local paths and retained approval
reference. A failed smoke, command failure, resource breach, or incomplete
matrix ends the proposed run with its receipts retained for disposition.

```bash
set -euo pipefail
: "${RES934_APPROVAL:?retained owner approval reference required}"
: "${REASON_PYTHON:?pinned CPython 3.13.13 CPU environment required}"
: "${REASON_NATIVE:?exact native Qwen3-1.7B snapshot required}"
: "${REASON_GGUF:?exact Qwen3-1.7B Q8_0 file required}"
: "${REASON_LLAMA_SERVER:?exact llama-server binary required}"
: "${RES934_ROOT:?new private output directory outside Git required}"
umask 077
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
timeout --signal=TERM --kill-after=5s 20s "$REASON_PYTHON" - \
  "$RES934_ROOT" "$REASON_NATIVE" "$REASON_GGUF" "$REASON_LLAMA_SERVER" <<'PY'
from pathlib import Path
import sys
from projects.reason.experiment_plan import ROOT, _source
from projects.reason.supervision import _outside_repository

for name in sys.argv[1:]:
    _outside_repository(Path(name), ROOT)
if _source()[1] is not None:
    raise SystemExit("RES-934 requires a clean accepted checkout")
PY
mkdir -- "$RES934_ROOT"
timing="$RES934_ROOT/wall-seconds.log"
experiment="$RES934_ROOT/evaluation"
timed() {
  local phase="$1" seconds="$2"
  shift 2
  /usr/bin/time -a -o "$timing" -f "$phase %e" \
    timeout --signal=TERM --kill-after=5s "$seconds" "$@"
}

timed smoke 595s "$REASON_PYTHON" -m projects.reason.profile_smoke \
  --candidate qwen17 --model-directory "$REASON_NATIVE" \
  --gguf-weights "$REASON_GGUF" --llama-binary "$REASON_LLAMA_SERVER" \
  --smoke --capacity > "$RES934_ROOT/smoke.json"

jq -e '
  .profile_hash == "sha256:d51e18a8df132c470eab739463fbffced394a1692139e2a2d4b820e5686a6192"
  and .engineering_only and .full_budget_probe
  and .native_gguf_tokenizer_parity_probes == 3 and .load_seconds <= 120
  and .short.finish == "eos" and .long.finish == "length" and .long.new_tokens == 1792
  and .long.prompt_tokens > 0 and .long.decode_tokens_per_second > 0
  and ((2048 * .long.prompt_seconds / .long.prompt_tokens)
       + (1400 / .long.decode_tokens_per_second) <= 260)
  and ((4096 * .long.prompt_seconds / .long.prompt_tokens)
       + (1650 / .long.decode_tokens_per_second) <= 380)
' "$RES934_ROOT/smoke.json" > /dev/null

jq --arg approval "$RES934_APPROVAL" '.authorization = $approval' \
  docs/qualification/RES-934-PROPOSED-PLAN.json > "$RES934_ROOT/pilot-spec.json"
manifest="$(timed prepare 40s "$REASON_PYTHON" -m projects.reason prepare \
  --spec "$RES934_ROOT/pilot-spec.json" --output "$experiment")"
printf '%s\n' "$manifest" > "$RES934_ROOT/experiment.sha256"

for session in 1 2; do
  limit=12
  if [ "$session" = 2 ]; then limit=9; fi
  timed "generate-$session" 3005s "$REASON_PYTHON" -m projects.reason generate \
    --experiment "$experiment" --manifest-sha256 "$manifest" --limit "$limit" \
    --authorization "$RES934_APPROVAL" --native "$REASON_NATIVE" \
    --weights "$REASON_GGUF" --binary "$REASON_LLAMA_SERVER" \
    > "$RES934_ROOT/generation-session-$session.json"
  jq -e --argjson expected "$((12 + 9 * (session - 1)))" \
    '.planned == 21 and .terminal == $expected' \
    "$RES934_ROOT/generation-session-$session.json" > /dev/null
done

for phase in verify score replay; do
  timed "$phase" 115s "$REASON_PYTHON" -m projects.reason "$phase" \
    --experiment "$experiment" --manifest-sha256 "$manifest" --native "$REASON_NATIVE" \
    > "$RES934_ROOT/$phase.sha256"
done
cmp "$RES934_ROOT/score.sha256" "$RES934_ROOT/replay.sha256"
jq -e '.wall_ceiling_met and .session_ceiling_met
       and .resources.generation_dispatches_charged <= 21' "$experiment/verified.json"
awk 'BEGIN {elapsed = 25} {elapsed += $2}
     END {print "charged_command_wall_seconds=" elapsed; exit elapsed > 7200}' \
  "$timing"
```

Keep the public plan, approval reference, smoke receipt, command timing,
session summaries, experiment manifest and digest, ledger and timing receipts,
verification receipt, and paired scores. Retain the failure artifacts if
either session cannot produce its planned terminal slots. Any replacement
workload or additional generation requires an explicit owner disposition.
