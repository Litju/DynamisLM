# RES-1028 — Science B1 baseline run

**Status:** authorized, not yet run. **Mission:** RES-1028. **Protocol:** `projects/science/bank/b1-protocol.json` (frozen in RES-1027; its status stays `PROPOSED_NOT_AUTHORIZED`, because the authorization is recorded here, in the plan and in the ledger).

## Authorization

On 2026-12-24 the owner replied "yes proceed" to the B1 decision. The proposal they approved was one existing Colab T4, one allocation, at most 90 minutes and 2.0 CU, and no purchase. The authorization covers this inference-only run of the untouched foundation on the development bank. It does not grant training, data admission, protected-material access, publication or a second allocation.

## What runs

* **Model:** untouched `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554`, NF4 with FP16 compute, loaded by the unchanged RES-957/960 loader.
* **Requests:** 96 closed-book, 24 retention and 38 evidence-provided, 158 in all, rendered by `projects.science.benchmark`. Order: closed-book, then retention, then evidence.
* **Delivery:** native chat template, one user turn, no system prompt, at most 4,096 new tokens, and no closing turn. A reply that reaches the limit is recorded as finish `length` and is incomplete.
* **Sampling:** the provider's settings (temperature 0.7, top-p 0.8, top-k 20). Each slot has its own random stream, seeded `1028 × 1000 + position`, so batch size does not change any reply's sampling.
* **Prompt length:** measured with the pinned tokenizer: closed-book at most 119 tokens, retention at most 53, evidence at most 2,268. The registered cap is 2,304.

## Code

* `projects/science/b1_remote.py`: the remote worker. It reuses the unchanged RES-960 runtime check, loader, slot decoder and native termination check, and receives only rendered prompts.
* `projects/science/b1_run.py`: the controller. It reuses the RES-960 Colab transport for allocation, polling, mirroring, teardown and the independent watchdog.

No Reason module is changed. The RES-965 and RES-967 replays rebuild their payloads from those files, so editing them would break the verification of historical evidence.

## Caps and stopping

* **Watchdog:** the independent watchdog ends the session at 75 minutes. That keeps 2.0 CU by itself, even at the highest accepted rate of 1.5 CU/h and with a stalled controller.
* **Spend:** new work stops at the earlier of 71 minutes and the point where the observed rate would spend 1.9 CU, including four minutes for release.
* **Billing time:** elapsed time is the larger of the wall clock and the monotonic clock, so host sleep is charged. The release check charges the larger of the balance drop and elapsed time at the observed rate.
* **One shot:** an exclusive allocation directory and an empty ledger are required, so a second dispatch from the same plan is refused.
* **Release:** a verified release requires an idle account afterwards, at most 90 minutes and at most 2.0 CU spent.
* **Missing slots:** unfinished slots are reported as missing and never regenerated. No rerun, resampling or prompt change happens after any reply is seen.

## Reproduction

```sh
uv run --frozen --group tokenizer-check python -m projects.science.b1_run prepare "$TOKENIZER"
uv sync --frozen
uv run python -m projects.science.b1_run dispatch "$PLAN_SHA256"
uv run python -m projects.science.b1_run replay "$PLAN_SHA256"
```

`$TOKENIZER` is a directory holding the four pinned tokenizer files that `recovery_worker.tokenizer_audit` checks. The run directory is `/var/tmp/dynamislm-res1028/b1`, outside the repository. Replies and grades are sealed development records: they must not be used as training targets.

## Result

Pending.
