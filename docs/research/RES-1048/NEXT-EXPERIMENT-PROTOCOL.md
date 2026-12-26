# Next Scientific Experiment Protocol: `EXP-SCI-V1.5-FACTRECORD-2X2` (RES-1048)

**Mission:** `RES-1048` (Designed for execution under repurposed `RES-1030` after P0/P1 CPU repairs `F-01`–`F-11`)
**Status:** `PROPOSED_PROTOCOL_NO_GPU_AUTHORIZED` (Requires explicit owner sign-off on the 48-row human corpus audit and compute charter before any GPU allocation or `RES-416` training grant)
**Companion Documents:** [`ROOT-CAUSE-AUDIT.md`](ROOT-CAUSE-AUDIT.md) · [`RESEARCH-METHODOLOGY.md`](RESEARCH-METHODOLOGY.md) · [`REPAIR-MAP.md`](REPAIR-MAP.md)

> [!IMPORTANT]
> This is the original proposal. [IMPLEMENTATION-REPORT.md](IMPLEMENTATION-REPORT.md#corrections-to-the-proposed-protocol) corrects its test role, reuse of B1, assumed counts and recipe claims. The corrections take precedence.

---

## 1. Executive Purpose & Verdict on Existing B2 / B3 Methodology

### 1.1 Why This Experiment Exists

`DynamisLM-Science V1` has never tested whether `Qwen3-4B-Instruct-2507` can learn domain scientific reasoning (`B3`), because `RES-1029` stalled twice inside an unidentifiable upstream bottleneck (`B2`): asking an unconstrained `14B` teacher to *invent* questions and `200–400` word prose-only answers from equation-stripped JATS text windows, and asking porous regexes (`F-01`, `F-02`, `F-04`) plus an under-calibrated `20B` AI reviewer (`F-07`) to certify scientific truth.

Running a third prompt tweak or a larger teacher qualification pilot on `B2` would spend another `1.5–3.0 CU` while leaving the core scientific question untouched and preserving five fatal flaws:
1. Unconstrained LLMs remain unreliable truth authorities for study-specific numbers, signs, intervals, and physical units (`48%` disputed rows among `gpt-oss-20b`'s Pilot 2 admissions).
2. Closed-book supervision on single-study empirical specifics (`open=False` on `28/48` packets) trains `4B` models to **hallucinate plausible study numbers** when uncertain (Gekhman et al., 2024; Kang et al., 2025).
3. `200–400` word list-free/heading-free targets compress `Qwen3-4B-Instruct-2507`'s native `720–1,006` token structured derivations, repeating the exact mechanism that caused `87%` length collapse in `RES-967` and reasoning degradation in `RES-957` (Tam et al., 2024).
4. Legacy `B3` (`b3-recovery-protocol.json`) runs unaccumulated `batch_size=1` QLoRA updates (`F-06`) and evaluates only `{Arm A, Arm B, Arm C}`—omitting **`Arm D` (`Adapted + Evidence`)** and a **Learning-Positive Control (`LPC`)**, making a negative result scientifically uninterpretable.

### 1.2 Retain / Amend / Replace Verdict on B2 & B3

| Component | Verdict | Scientific & Engineering Justification |
|---|---|---|
| **B0 Benchmark (`96` paired items + `24` retention probes) & B1 Sealed Baseline (`RES-1028`)** | **RETAIN** | Validated contrast-pair design (`29/96` closed-book, `19/38` evidence, `24/24` retention) with zero-cost historical comparability; supplemented (not modified) by `v1.1` strict unit scoring (`F-08`), `24` LPC probes, and `36` lineage-disjoint non-bank `split-v3` items |
| **Frozen Lineage Graph & Rights Split (`split-v3.json`, `lineage-v3.json`, `RES-417` overlap screen, `retention-v2.json` OASST1)** | **RETAIN** | Connected-component source separation (`33 train / 4 screen / 8 test` CC BY/CC0 articles) and `96` Apache-2.0 human retention prompts are sound and prevent source leakage |
| **B2 Autonomous Teacher Q&A Generation & Raw-Yield Qualification (`36/48` gate)** | **REPLACE** | Replace unconstrained `Qwen3-14B` Q&A invention with **`B2.5`: Verified `ScientificFactRecord` + Domain RAFT Multi-Perspective Supervision** (`180` deterministic & verbatim-JATS records × 4 native-length views, gated by repaired `F-01`–`F-05` verifiers + a **48-row blind human precision audit $\ge 95\%$**) |
| **B3 Optimization, Factorial Arms & Judge Calibration (`b3-recovery-protocol.json`)** | **AMEND** | (1) Repair QLoRA to `grad_accum=16` (`effective_batch=16`), `skipped_updates == 0`, and `b1_remote` RNG/EOS parity (`F-06`); (2) add **`Arm D` (`Adapted + Evidence`)** to form a full **$2 \times 2$ (`Adaptation × Evidence`) factorial** + **24-item LPC** (`F-10`); (3) replace NLL checkpoint gating with a **deterministic LPC + retention + length-ratio veto** (`F-09`); (4) add a **32-item human gold anchor + PPI / Rogan–Gladen judge bias correction** (`F-07`) |

---

## 2. Research Hypotheses & Prospective Falsification Conditions

Let $Y_A, Y_B$ denote closed-book accuracy (`Untouched`, `Adapted`) and $Y_C, Y_D$ denote open-book evidence-conditioned accuracy (`Untouched + Evidence`, `Adapted + Evidence`). Let $J_A, J_B$ denote **Pair-Joint Counterfactual Accuracy** (fraction of contrast pairs where *both* `direct` and `counterfactual` items pass simultaneously).

| ID | Hypothesis | Exact Metric & Stratum | Prospective Confirmation Threshold | Falsification Condition & Diagnostic Meaning |
|---|---|---|---|---|
| **$H_{\text{LPC}}$** | **Optimization & Parametric Storage Sanity:** Repaired `r=32` QLoRA on multi-perspective native-length `FactRecord`s stores directly taught domain concepts in `Qwen3-4B` weights without collapsing generation format | Accuracy & Pair-Joint Accuracy on `24` `LPC` probes (`12` directly taught `train` concepts × `{paraphrase, counterfactual}`) | `Y_B(LPC) >= 75.0%` (`>= 18/24`) **and** `Y_B(LPC) - Y_A(LPC) >= +25.0 pp` | **`Y_B(LPC) < 75.0%` or gain `< +25 pp`:** Falsifies QLoRA capacity/hyperparameter/verbalization fidelity *before* transfer claims are evaluated |
| **$H_1$** | **Closed-Book Domain Generalization:** Multi-perspective `FactRecord` training improves closed-book scientific problem solving across unseen wording and independent concept clusters | Paired delta $\Delta_{\text{closed}} = Y_B - Y_A$ across all `66` closed-book clusters (`132` items: `96` `B0` + `36` non-bank `split-v3` `test`), and separately on `B0` (`96` items) | $\hat{\Delta}_{\text{PPI, closed}} \ge +14.5\text{ pp}$ (`>= +15.0 pp` on `B0`, i.e. `>= 44/96` raw conservative) with 95% paired cluster-bootstrap lower bound `> 0` | **`95% CI` includes `0` while $H_{\text{LPC}}$ passes:** Proves `4B` QLoRA memorizes taught concepts (`Exposed > Unseen`) or local laws without broad closed-book transfer across unseen families |
| **$H_2$** | **Learned Evidence Utilization & Comparability Discipline (Domain RAFT):** Training with oracle passages + non-comparable distractors improves open-book scientific accuracy and suppresses severe methodological errors beyond raw retrieval alone | Paired delta $\Delta_{\text{evidence}} = Y_D - Y_C$ across `56` open-book items (`38` `B0` evidence + `18` non-bank RAFT distractor test items) and severe-error count | $\hat{\Delta}_{\text{PPI, evidence}} \ge +16.0\text{ pp}$ (95% cluster-bootstrap lower bound `> 0`) **and** severe-error rate reduced by `>= 50%` relative to `Arm C` (`9/38 = 23.7% -> <= 11.8%`) | **`Y_D - Y_C` indistinguishable from `0`:** Falsifies RAFT evidence-reading adaptation; indicates open-book errors stem from prompt/evidence framing or 4B reasoning ceiling rather than trainable comparability habits |
| **$H_3$** | **Counterfactual Boundary Sensitivity:** Contrastive twin supervision improves genuine premise-sensitive discrimination rather than shifting refusal thresholds | Pair-Joint Counterfactual delta $J_B - J_A$ across the `66` closed-book contrast pairs (`48` `B0` + `18` non-bank) | $J_B - J_A \ge +12.0\text{ pp}$ with 95% cluster-bootstrap lower bound `> 0`, and over-refusal (`E7`) does not increase by `> 5 pp` | **Single-item accuracy rises while $J_B - J_A \le 0$:** Exposes a superficial prior shift (e.g. blanket hedging/refusal) rather than causal scientific reasoning |
| **$H_{\text{Safe}}$** | **General Retention & Native Workspace Preservation (Hard Veto):** Domain adaptation preserves general non-domain reasoning and native step-by-step derivation depth | `24` frozen `B0` deterministic retention probes (`retention.py`), median token length ratio, and closed-book severe errors | Retention `>= 22/24` (`<= 2` losses vs `24/24` `B1`), length ratio `len(B)/len(A) in [0.70, 1.40]`, and `severe(B) <= severe(A)` | **Any criterion violated:** Automatic `NO_GO` veto on checkpoint promotion regardless of `H1`/`H2` gains |

---

## 3. Dataset Construction & Scientifically Justified Supervision (`FactRecord-SFT + RAFT`)

### 3.1 Separating Truth Construction from Student-Compatible Prose Verbalization

Every supervision example is derived from an immutable, schema-validated **`ScientificFactRecord`** (`projects/science/fact_records.py`, repair `F-04` + `F-11`) constructed **entirely on CPU** from two authoritative sources—never invented by an unconstrained LLM:

| Source Class | Record Count | Domains Covered (`20` records × `9` domains = `180` records) | Authoritative Truth Anchor |
|---|---|---|---|
| **Class 1: `ENGINE_DETERMINISTIC` (`RES-71` Python Authority)** | **`75` records** | `biomechanics` (`20`), `strength_power` (`16`), `football_field` (`14`), `measurement` (`15`), `statistics` comparability/claim boundaries (`10`) | Direct execution of qualified `src/dynamislm/` operations (`RES-34`–`RES-71`: CMJ impulse-momentum vs flight-time estimators, weighing/onset preconditions, IMTP/VBT Force-Velocity & 1RM estimation, sprint split/momentum & Yo-Yo/30-15 field metrics, acute/chronic load & monotony, `ICC`/`SEM`/`MDC95`/`SWC` uncertainty, and `RES-70` cross-device bridge refusal) on synthetic clearly-tagged athlete fixtures |
| **Class 2: `JATS_SOURCE_BOUND` (`split-v3` `train` OA Literature)** | **`105` records** | `exercise_physiology` (`20`), `neuromuscular` (`20`), `modelling_training` (`20`), `signal_processing` (`20`), `statistics` (`10`), `measurement` (`5`), `football_field` (`6`), `strength_power` (`4`) | Extracted from the `33` rights-verified CC BY / CC0 `train`-role publications in `projects/science/b2/split-v3.json` using `b2_raw.passages_v2` (`F-03`, preserving `<inline-formula>`, `<disp-formula>`, `<table-wrap>`, and `<list>`). Every claim in the record binds an exact verbatim substring of the JATS passage, signed SI quantities `(sign, value, unit, dim)`, explicit cohort/device population scope, and `SCIENTIFIC_CONSTITUTION_V2` maximum supported claim level |

*(In parallel, `9` `screen`-role fact records are built from the `4` `split-v3` `screen` articles + engine fixtures for deterministic checkpoint screening, and `18` `test`-role fact records are built from the `8` `split-v3` `test` articles for lineage-disjoint evaluation—strictly honoring `split-v3` connected components so zero publications or lineage clusters ever cross `train`, `screen`, and `test`.)*

### 3.2 Four Multi-Perspective Views per `ScientificFactRecord` (`720` Domain Rows + `240` Native Replay Rows = `960` Total Rows)

Following Allen-Zhu & Li (ICML 2024) on multi-view knowledge extractability, Gekhman et al. (EMNLP 2024) on never supervising unfamiliar empirical specifics closed-book, and Zhang et al. (COLM 2024) on Domain RAFT, each of the `180` `train` `ScientificFactRecord`s is rendered into **four distinct functional views**:

1. **View 1 — Portable Mechanism / Methodological Law (`Closed-Book`, `180` rows):** Self-contained question testing the general physiological mechanism, biomechanical identity, signal-processing rule (e.g., Nyquist / Winter dual-pass zero-lag Butterworth cutoff adjustment), or measurement principle—**with zero unstated study-specific numbers**.
2. **View 2 — Step-by-Step Dimensional Calculation (`Closed-Book` when all inputs are stated in prompt; `Open-Book` when reading a JATS study table, `180` rows):** Full symbolic equation, dimensional unit check, intermediate SI values, and final interpreted quantity verified by `quantities_v2` (`F-01`, `F-02`).
3. **View 3 — Single-Premise Counterfactual Twin (`Closed-Book` or `Open-Book` matched to View 1/2, `180` rows):** Minimal edit to View 1 or View 2 flipping one authority-bearing condition (e.g., quiet-standing initial velocity non-zero -> invalidate impulse-momentum integration; observational cohort -> refuse causal prescription; observed change `< MDC95` -> classify within measurement noise; unbridged optical vs force-plate jump height -> refuse pooling).
4. **View 4 — Domain RAFT Evidence Synthesis & Non-Comparable Distractor Critique (`Open-Book`, `180` rows):** User turn presents `(a)` the oracle JATS passage/table and `(b)` a topically adjacent *non-comparable distractor passage* (drawn from a different `train`-role article with incompatible device, protocol, or cohort—plus `15%` distractor-only abstention trials where *neither* passage supports the requested claim!). Assistant response quotes exact supporting spans, explicitly rejects the distractor's incompatible protocol/population, and bounds the conclusion to `SCIENTIFIC_CONSTITUTION_V2`'s supported claim ceiling.
5. **General Capability & Native Length Replay (`25%` mixture = `240` rows):** Drawn from `projects/science/b2/retention-v2.json` (Apache-2.0 human-written OASST1 general math, coding, reasoning, and writing prompts, augmented if needed from the same screened Apache-2.0 OASST1 pool under `RES-417` zero-overlap rules) paired with **untouched `Qwen3-4B-Instruct-2507`'s own native high-quality completions** (`temp=0.2` / deterministic greedy-verified) so the adapter experiences **zero KL distribution drift** on general prompts!

### 3.3 On-Policy Student-Compatible Verbalization & Pre-Training Quality Gates

How are the assistant prose targets for Views 1–4 rendered without repeating `RES-957`/`RES-967` template collapse or `RES-1029` 14B hallucinations?
- **On-Policy `FactRecord`-Constrained Student Verbalization (Architecture `G1`):** Rather than asking `Qwen3-14B` to invent facts under a `200–400` word ban, we condition **`Qwen3-4B-Instruct-2507` itself** offline on the full structured `ScientificFactRecord` JSON ("authoritative specification sheet") to draft the natural structured pedagogical explanation (`~550–950` tokens, allowing natural Markdown headings, numbered derivations, and bulleted assumptions—matching `B1`'s `720–1,006` token native median!), **and then strip the `ScientificFactRecord` cheat-sheet from the saved `user` prompt** on closed-book views!
- **Three Hard Fail-Closed Pre-Training Admission Gates (CPU + Human):**
  1. **Deterministic Verification (`100%` of `960` rows):** Every row must pass `F-01` (signed SI quantity & unit provenance on both `user` and `assistant`, zero question-laundered numbers, zero untraced united integers), `F-02` (exact dimensional consistency on every equation), `F-04` (exact verbatim substring presence for all open-book citations + expected counterfactual polarity/decision match), `F-05` (no `<200`-token collapsed stubs, median completion tokens within `[540, 970]`), and `RES-417` (`0` exact/13-gram/50-char/17-cue hits against all `96` `B0` items, `24` retention probes, and `54` non-bank test items). Any failing candidate is regenerated (`max 2` retries) or dropped cleanly—**never padded to hit an arbitrary yield quota**.
  2. **Domain Coverage Floor:** After deterministic filtering, each of the `9` domains must retain at least `16` complete 4-view concept clusters (`>= 576` domain rows minimum; target `720`).
  3. **Stratified 48-Row Blind Human Precision Gate (Mandatory Before Any Student Training):** The owner / domain scientist audits a stratified random sample of **`48` post-filter domain rows** (`5–6` per domain across Views 1–4; ~35–45 minutes total). **Hard Gate:** **`>= 46/48` (`>= 95.8%`) factually & methodologically accurate AND `0/48` severe scientific errors.** If `< 46/48` or `>= 1` severe error occurs, training does **not** launch; the deterministic `FactRecord` extractor rule that let the defect slip is fixed on CPU first.

---

## 4. Foundation Checkpoint, Training Objective & Optimization Configuration

| Parameter | Exact Value | Scientific Justification |
|---|---|---|
| **Foundation Checkpoint** | `Qwen/Qwen3-4B-Instruct-2507` @ `cdbee75f17c01a7cc42f958dc650907174af0554` | Qualified in `RES-419` / `RES-950` / `RES-1028`; Apache-2.0; native non-thinking ChatML (`151645` `<\|im_end\|>`, secondary EOS `151643`); exact parity with sealed `B1` baseline |
| **Chat Template & Loss Mask** | Native `apply_chat_template` (`add_generation_prompt=False` for train), **assistant-only cross-entropy loss including terminal `<\|im_end\|>`** | Verified by `audit_supervision()`; never trains on user prompts or non-comparable distractor passages |
| **Quantization & Adapter** | 4-bit NF4 base (`bnb_4bit_use_double_quant=True`, `compute_dtype=torch.float16` on T4 with **FP32 LoRA master weights & loss reduction**), LoRA `r=32, lora_alpha=64, lora_dropout=0.05` on `q_proj, k_proj, v_proj, o_proj, up_proj, down_proj, gate_proj` (`~66M` trainable params) | Targets all attention + MLP projections (Biderman et al., 2024; Dettmers et al., 2023); FP32 master weights + conservative scaler (`init_scale=2**12`) eliminate `worker.py`'s recurring FP16 overflow skipped updates (`F-06`) |
| **Batching & Step Schedule** | `per_device_train_batch_size=1`, **`gradient_accumulation_steps=16` (`effective_batch_size=16`)**, stratified batch sampler (4 distinct domains × 4 views or replay per step), **`2` epochs = `120` optimizer steps** (`960 / 16 * 2`), checkpoints saved at **Epoch 1 (`step 60`)** and **Epoch 2 (`step 120`)** | `batch_size=1` avoids T4 padding VRAM waste on `2,560`-token sequences while `grad_accum=16` reduces gradient variance `4×`; `2` epochs × `4` views = **`8` multi-perspective gradient exposures per concept** without multi-epoch memorization hallucination (Gekhman et al., 2024) |
| **Optimizer & Regularization** | Paged `AdamW` (`lr=5e-5`, cosine decay, `warmup_ratio=0.10` [`12` steps], `weight_decay=0.01`, `max_grad_norm=1.0`), `max_seq_length=2560`, gradient checkpointing enabled | `lr=5e-5` with `16`-sample accumulated batches prevents destructive early adapter jumps; `2,560` tokens accommodates full RAFT dual-passage prompts (`~1,200` tok) + native `~950`-token derivations without truncation |
| **Hard Training Invariant** | `skipped_updates == 0`, finite step losses, base NF4 tensor digest unchanged | Enforced deterministically before checkpoint screening (`F-06`) |
| **Inference Parity** | Exact `b1_remote.py` / `recovery_decode.py` configuration: `temperature=0.7, top_p=0.8, top_k=20`, per-slot RNG `seed * 1000 + pos`, `stop_ids=[151645, 151643]`, `max_new_tokens=2048` (`closed_book` / `retention` / `LPC`) and `3072` (`evidence`) | Guarantees `0.0` decoding confound against sealed `RES-1028` `B1` replies |

---

## 5. Experimental Arms, Evaluation Splits & Sample Adequacy

### 5.1 Full $2 \times 2$ (`Adaptation × Evidence`) Factorial + Controls

| Arm | Model Weights | Evidence Condition | Evaluated Slots | New GPU Generations Needed |
|---|---|---|---|---|
| **Arm A** | Untouched `Qwen3-4B-Instruct-2507` | **Closed-Book** | `96` `B0` closed-book *(reuse sealed `B1`)* + `24` `B0` retention *(reuse sealed `B1`)* + `24` `LPC` + `36` non-bank `split-v3` `test` | **`60` new generations** (`120` reused byte-exact from `RES-1028` `B1`!) |
| **Arm B** | Adapted `FactRecord + RAFT` QLoRA | **Closed-Book** | `96` `B0` closed-book + `24` `B0` retention + `24` `LPC` + `36` non-bank `split-v3` `test` | **`180` generations** |
| **Arm C** | Untouched `Qwen3-4B-Instruct-2507` | **Open-Book Evidence** | `38` `B0` evidence *(reuse sealed `B1`)* + `18` non-bank `split-v3` RAFT distractor `test` | **`18` new generations** (`38` reused byte-exact from `RES-1028` `B1`!) |
| **Arm D** | Adapted `FactRecord + RAFT` QLoRA | **Open-Book Evidence** | `38` `B0` evidence + `18` non-bank `split-v3` RAFT distractor `test` | **`56` generations** |

*Total new evaluation generations across all 4 arms:* **`314` requests** (plus `48` short deterministic checkpoint-screen generations comparing Epoch 1 vs Epoch 2 on the `16` `screen`-role items + `24` retention probes if both checkpoints complete cleanly).

### 5.2 Orthogonal Evaluation Strata & Statistical Adequacy

1. **Stratum 0 — Learning-Positive Control (`24` items, `12` pairs):** `12` `train` `ScientificFactRecord`s (at least 1 per domain, favoring concepts where untouched `B1` failed analogous physics/physiology) tested under `<4-gram`-overlap paraphrase + single-premise counterfactual flip.
2. **Stratum 1 — Exposed-Concept Generalization (`62` `B0` closed-book items, `31` contrast pairs):** Frozen `concept-split.json` `exposed` groups where training teaches the general domain principle from independent OA sources (`0` benchmark overlap), testing cross-source & unseen-wording transfer (`80%` power MDE `~21.1 pp`).
3. **Stratum 2 — Unseen-Concept & Lineage-Disjoint Generalization (`70` closed-book items, `35` contrast pairs):** `34` `B0` `unseen` items (`17` groups excluded from training concepts) + `36` non-bank items (`18` contrast pairs authored deterministically from `split-v3`'s `8` lineage-disjoint `test` articles), testing out-of-concept structural generalization (`80%` power MDE `~19.9 pp`; combined `66`-cluster closed-book MDE **`+14.5 pp`**).
4. **Stratum 3 — Open-Book Evidence & Distractor Discipline (`56` items across `45` clusters):** `38` `B0` evidence items + `18` non-bank RAFT oracle+distractor items from `split-v3` `test` articles (`80%` power MDE **`+16.2 pp`** on `D - C`; direct test of severe-error suppression).
5. **Stratum 4 — Deterministic General Retention & Workspace Stability (`24` `B0` retention items + token-length ratio):** Zero-judge deterministic check (`retention.py`).

---

## 6. Verified Accounting Constraint & Bounded Resource Estimate

### 6.1 Exact Audit of Remaining `RES-1029` Compute Ledger

Direct replay of `/var/tmp/dynamislm-res1029/campaign-v2/ledger.jsonl` (`campaign.spent(LEDGER)`) establishes:
- **Original `RES-1029` Campaign Envelope:** `3` GPU allocations, `600.0` GPU minutes (`36,000 s`), `15.00 CU` (`447.05 CU` opening Colab Pro+ balance).
- **Consumed in `RES-1029` (`reviewer_calibration` + `teacher_pilot`):** `2` allocations, `129.994 min` (`7,799.65 s`), `2.8599 CU` metered (`2.52 CU` settled balance drop: `447.05 -> 444.53 CU`).
- **Remaining Unspent Balance on `RES-1029` Envelope:** **`1` GPU allocation, `470.006` GPU minutes (`7.83 hours`), and `12.1401 CU` metered (`12.48 CU` settled)**.

> [!WARNING]
> **Authorization Boundary:** Per `AGENTS.md` and `RES-1048` §9 & §11, this remaining `12.14 CU / 470 min / 1 allocation` ledger balance is verified strictly as a **resource design constraint**, **NOT** an authorization to launch training. `EXP-SCI-V1.5-FACTRECORD-2X2` introduces a new supervision architecture and student training recipe (`RES-416` grant required) and therefore requires an explicit owner charter approval on `RES-1030` before spending a single GPU second.

### 6.2 Compute Budget: Fitting Inside a Single Allocation (`1` Allocation, `~150`–`175` Min, `~3.4`–`4.0` CU) vs. Two-Stage On-Policy Option

Empirically calibrated from DynamisLM's measured T4 rates (`RES-1028` `B1`: `158` `Qwen3-4B` requests in `2,693 s` = **`17.04 s/request`** at batch size 4; `RES-967`: `360` QLoRA steps in `693 s` -> `960` rows × `2` epochs = `1,920` forward-backward micro-steps at `~1.15 s/micro-step` = **`~37 min`** on T4; observed T4 burn rate **`1.32–1.37 CU/hour`**):

| Execution Option | Allocations | T4 Wall-Clock Breakdown | Metered CU (`@ 1.37 CU/h`) | Fits `<= 1 Alloc / 470 Min / 12.14 CU`? | Trade-off |
|---|---|---|---|---|---|
| **Option 1 (Single-Allocation Turnkey — Fits 1-Allocation Constraint!)** | **`1` T4 allocation** | • Setup & model/tokenizer digest verify: `6 min`<br>• *(Optional in-allocation on-policy verbalization of 180 FactRecords if not pre-authored on CPU, OR skip if deterministic/CPU-templated + human-audited offline)*: `0 min` (offline authored & human-audited *before* GPU!)<br>• QLoRA Training (`960` rows, `2` epochs, `grad_accum=16`): `38 min`<br>• Deterministic Checkpoint Screen (`Epoch 1` vs `Epoch 2` on `40` deterministic probes): `11 min`<br>• New Baseline Parity Slices (`60` Arm A + `18` Arm C): `23 min`<br>• Adapted Student Evaluation (`180` Arm B + `56` Arm D): `71 min`<br>• Mirroring, SHA-256 verification & teardown buffer: `8 min`<br>**Total: `~157 minutes` (`2.62 h`; cap `210 min`)** | **`~3.58 CU`** (hard cap `5.0 CU`) | **YES** (`1/1` alloc, `157 / 470` min = `33%`, `3.58 / 12.14` CU = `29%`) | Requires `FactRecord` prose verbalizations to be prepared offline before the single GPU allocation so the mandatory 48-row human audit happens *prior* to allocating the GPU |
| **Option 2 (Recommended Two-Allocation Human-Gated Charter under `RES-1030`)** | **`2` T4 allocations** | **Alloc 1 (`~75 min`, `~1.71 CU`):** On-policy `Qwen3-4B` FactRecord-constrained candidate verbalization (`720` domain + `240` OASST1 native replay rows) + deterministic `F-01`–`F-05` filtering -> release GPU!<br>**Offline Human Gate (`0 CU`, `~40 min`):** Owner audits 48 stratified rows (`>=95%` accuracy, `0` severe) & signs `RES-416` exact-byte grant.<br>**Alloc 2 (`~157 min`, `~3.58 CU`):** QLoRA train + deterministic checkpoint screen + full $2 \times 2$ (`314` generation) evaluation.<br>**Total: `~232 minutes` (`3.87 h`)** | **`~5.29 CU`** (hard cap `7.0 CU`) | Fits `470 min` (`49%`) & `12.14 CU` (`44%`); uses `2` allocations under fresh `RES-1030` charter | **Highest scientific rigor:** Combines pure native `Qwen3-4B` token distribution (`G1`) with an offline human gate *between* corpus generation and student training so zero training CU is risked on unaudited data |

*(Post-GPU dual-judge scoring via OpenRouter [`gpt-oss-120b` + `Qwen3-Next-80B`] for the `314` new generations costs `~$0.45–$0.75` and `0` Colab CU, identical to `RES-1028` `B1`.)*

---

## 7. Prospective Stopping Rules & Complete Outcome Interpretation Matrix

### 7.1 Hard Stopping Rules (No Post-Hoc Overrides)

1. **Stop Gate 1 (Pre-Training Corpus Precision):** If deterministic admission drops any domain below `16` 4-view concept clusters, OR if the 48-row blind human audit yields `< 46/48` (`< 95.8%`) accuracy or `>= 1/48` severe errors -> **STOP (`0` training GPU spent)**. Repair the specific `FactRecord` or `quantities_v2` rule on CPU and re-audit.
2. **Stop Gate 2 (Training Numerical Health):** If `skipped_updates > 0`, training loss becomes `NaN`/`Inf`, or frozen NF4 base digest changes -> **STOP immediately before evaluation**; classify as `INVALIDATED_INFRASTRUCTURE` (`F-06` regression).
3. **Stop Gate 3 (Deterministic Checkpoint Veto — Epoch 1 vs Epoch 2):** Evaluate both saved adapters (`step 60` and `step 120`) on the deterministic CPU-scored screen (`16` `screen` items + `24` `B0` retention probes):
   - Veto any checkpoint with `retention < 22/24`, `median_tokens < 0.70 * baseline`, or `< 50%` screen accuracy.
   - Select the non-vetoed checkpoint with higher deterministic screen pair-joint accuracy (ties go to Epoch 1 `step 60` to minimize overfitting).
   - If *both* checkpoints fail the retention or length-ratio veto -> **STOP full evaluation early**, record `FALSIFIED_RETENTION_OR_COLLAPSE`, and save ~70 GPU minutes.

### 7.2 Complete 8-Outcome Scientific Interpretation & Next-Decision Matrix

Because `LPC`, `Arm B - Arm A` (Closed-Book), and `Arm D - Arm C` (Open-Book Evidence) are orthogonal, **every possible experimental outcome—positive, mixed, or negative—produces clean, actionable scientific information**:

| Outcome Profile | `H_LPC` (`24` Taught Probes) | `H1: B - A` (Closed-Book) | `H2: D - C` (Open-Book RAFT) | `H_Safe` (Retention & Length) | Causal Scientific Interpretation | Pre-Committed Next Decision |
|---|---|---|---|---|---|---|
| **1. Full Breakthrough (`VALIDATED_ADVANCE`)** | **PASS** (`>=75%`) | **PASS** (`CI > 0`, `>=+14.5 pp`) | **PASS** (`CI > 0`, severe `-50%`) | **PASS** | `Qwen3-4B` QLoRA internalizes both portable scientific laws/equations closed-book and evidence/comparability discipline open-book when given clean multi-view supervision | Advance to `RES-1031` independent qualification; port `FactRecord + RAFT` methodology to `Action V2` & `Reason V2` |
| **2. Parametric-Only Gain** | **PASS** | **PASS** | **NULL** | **PASS** | Weights learned domain formulas/mechanisms closed-book, but open-book prompt/distractor synthesis hit prompt-attention or context-utilization limits | Keep closed-book `FactRecord` weights; diagnose `Arm D` failures (`E6` distractor vs `E3` bridge) and refine open-book citation structure |
| **3. Evidence-Discipline Gain Only (`PARTIAL_EVIDENCE_ONLY_GAIN`)** | **PASS** | **NULL** (or Exposed `+`, Unseen `0`) | **PASS** (`CI > 0`, severe `-50%`) | **PASS** | Confirming Ovadia et al. (2024) at `4B`: QLoRA has bounded closed-book capacity for broad unseen domain trivia, **but successfully learns how to read domain evidence, enforce comparability, and suppress severe errors!** | Pivot DynamisLM product architecture explicitly to **Retrieval + RAFT-Adapted Specialized 4B Model + `RES-71` Engines**; expand OA retrieval index rather than chasing closed-book memorization |
| **4. Local Memorization Without Structural Transfer** | **PASS** (`>=75%`) | **NULL** (`Exposed >> Unseen ~ 0`) | **NULL** | **PASS** | `180` concepts (`960` rows) succeeded locally (`LPC` proves optimizer & supervision work!), but `9`-domain concept density (`20` concepts/domain) is too sparse to cover unseen clusters | **Scale `FactRecord` breadth on CPU** (`180 -> 500` records across additional CC BY OA papers + `RES-71` compositions) without changing trainer or prompt recipe |
| **5. Capacity / Rank Bottleneck on `4B` QLoRA** | **FAIL** (`<75%`) | **NULL** | **NULL** | **PASS** (no collapse, `0` skips) | With verified `>=95%`-clean targets, native length, and `grad_accum=16`, failure even on directly taught `LPC` concepts proves **`r=32` NF4 QLoRA under-fits new domain knowledge at `4B`** | Run a `30`-minute single-variable ablation on `LPC` only: `r=64` / `BF16` LoRA on L4 (or `Qwen3-8B` candidate check) before any further dataset work |
| **6. Regularization / Replay Trade-Off Violation** | **PASS** | **PASS** or **NULL** | Any | **FAIL** (Retention `<22/24` or length `<0.70×`) | Supervision signal overwrote general weights despite `25%` native replay (or `lr=5e-5` too aggressive at Epoch 2) | Select Epoch 1 (`step 60`) if clean; otherwise raise native replay to `40%` and lower `lr` to `2e-5` |
| **7. Superficial Refusal / Hedging Shift** | **PASS** | Single-item `+`, **`Pair-Joint J_B - J_A <= 0`** | Any | **PASS** | Adapter learned a conservative refusal prior (`E7` rises on `direct`, `counterfactual` rises by luck) rather than true causal premise discrimination | Re-balance `View 3` counterfactual pairs (`50%` affirmative-when-valid flips vs `50%` refusal-when-invalid flips) |
| **8. Judge Ambiguity Ceiling** | **PASS** | Deterministic math `+`, AI Judge `NULL` (`>20%` `AMBIGUOUS`), Human PPI `+` | Similar | **PASS** | Deterministic math & human gold slice show real model improvement that dual-LLM judge rubric fails to resolve cleanly | Upgrade atomic judge rubric using the 32-item human disagreement log; rely on PPI human-calibrated estimator rather than raw `both_agree_correct` |

---

## 8. Critical Final Self-Review: Counterarguments, Untested Assumptions & Remaining Uncertainties

Acting as an independent principal researcher requires scrutinizing our own redesign as aggressively as we audited `RES-832`–`RES-1029`. Below are the strongest counterarguments against `FactRecord-SFT + RAFT` and `EXP-SCI-V1.5-FACTRECORD-2X2`, how the design mitigates them, and what remains genuinely uncertain until empirical data arrive.

### 8.1 Strongest Counterarguments & Failure Modes of Our Proposal

1. **Counterargument 1 — *"Doesn't replacing autonomous teacher generation with `ScientificFactRecord`s just shift the bottleneck to slow manual human authoring?"***
   - *Force of the critique:* If a domain scientist had to hand-write `960` full Q&A essays, the workflow would never scale beyond a toy pilot.
   - *Mitigation & residual risk:* Humans do **not** write `960` essays. `75/180` (`42%`) of the records are generated **100% mechanically** from the already-qualified `81` `RES-71` Python operations (`F-11`), and the remaining `105/180` JATS records extract structured `(verbatim_quote, signed_quantity, unit, population, claim_ceiling)` tuples from `33` `passages_v2` XMLs—with prose verbalized automatically by `Qwen3-4B` conditioned on the `FactRecord` and checked deterministically (`F-01`–`F-05`). Human effort is bounded strictly to **~45 minutes auditing a 48-row stratified sample** + **~45 minutes grading the 32-pair PPI evaluation anchor**. However, scaling from `180` to `2,000+` JATS records later will require semi-automated structured table/equation extraction with spot-auditing rather than manual record curation.
2. **Counterargument 2 — *"Literature (`Ovadia et al., 2024`; `Biderman et al., 2024`) shows small LoRA adapters struggle to inject novel closed-book facts. What if `Arm B - Arm A` is near zero even with 100% clean supervision?"***
   - *Force of the critique:* Very real. On a `4B` NF4 model with `180` concepts (`20` per domain), closed-book recall on *unseen* concept families (`Stratum 2`, `35` clusters) may show modest or null gain (`< +10 pp`).
   - *Why the experiment is still decisive:* That is **precisely why `EXP-SCI-V1.5-FACTRECORD-2X2` includes `LPC`, `Stratum 1 (Exposed)` vs `Stratum 2 (Unseen)`, AND `Arm D (Adapted + Evidence)`!** In legacy `B3`, a closed-book null would have been a dead end. Here, Outcome Profiles `3`, `4`, and `5` cleanly distinguish *capacity failure* (`LPC` fail) from *coverage sparsity* (`Exposed` pass, `Unseen` null) from *evidence-reasoning specialization* (`Arm D >> Arm C`), preventing wasted blind compute either way.
3. **Counterargument 3 — *"Could multi-view rendering from structured `ScientificFactRecord`s re-introduce subtle synthetic template shortcuts (repeating `RES-967`)?"***
   - *Force of the critique:* In `RES-967`, `10` deterministic scenarios × `9` surface templates (`90` rows) induced severe templating and length collapse.
   - *Mitigation:* Three structural differences break the `RES-967` failure mechanism: (a) **`18×` higher underlying concept diversity** (`180` distinct records across `33` real OA papers + `81` `RES-71` operations vs `10` toy templates), (b) **on-policy `Qwen3-4B` natural prose verbalization (`540–970` tokens)** rather than rigid `100`-token slot-filled strings, and (c) **contrastive `Pair-Joint` counterfactual twins + `25%` human OASST1 replay**, ensuring no surface cue predicts affirmative vs refusal answers.
4. **Counterargument 4 — *"Does on-policy student verbalization (`G1`, `Qwen3-4B` conditioned on `FactRecord`) cap reasoning quality at `4B` compared to a frontier teacher?"***
   - *Force of the critique:* A frontier reasoning teacher could in principle write deeper pedagogical explanations than `Qwen3-4B`.
   - *Why `G1` is superior here:* Under our verified constraints (Apache-2.0/CC BY training rights and single Colab T4), frontier proprietary APIs cannot legally or contractually generate training targets, and `Qwen3-14B` unconstrained generation already failed twice (`RES-1029`). Crucially, when **`Qwen3-4B` is given the exact gold `ScientificFactRecord` (verified equation, numbers, units, and verbatim passage) in-context during offline synthesis**, its task reduces from *open-ended knowledge recall* (`30%` baseline) to *faithful structured exposition checked by deterministic `F-01`–`F-04` filters*—while guaranteeing zero cross-model token distribution mismatch!

### 8.2 Untested Assumptions & Remaining Uncertainties

1. **True Post-`F-03` Quantitative Density of the 33 `train` Articles (`Plausible / Pending F-03 Run`):** While CPU inspection confirmed `b2_raw.py` deleted `<table-wrap>`, `<disp-formula>`, and every `<p>` containing `<inline-formula>`, the exact number of clean quantitative equations recovered across all `33` `train` JATS XMLs under `passages_v2` must be measured empirically during `F-03` execution. (`Class 1` `RES-71` deterministic records guarantee quantitative coverage in 5 of 9 domains regardless.)
2. **Intra-Cluster Discordance Variance ($\sigma_d$) Between Untouched and Adapted `Qwen3-4B` (`Unknown Until Arm B/D Run`):** Our MDE calculations (`+14.5 pp` across `66` closed-book clusters; `+16.2 pp` across `56` open-book items) use empirical paired-LLM discordance priors ($\psi \approx 0.25–0.30$). Moderate improvements of `+7` to `+11 pp` remain underpowered at `N = 132` / `56` and would register as positive point estimates with wide CIs—an inescapable statistical boundary of a ~100-item benchmark that must be reported honestly rather than over-claimed.
3. **4-Bit NF4 vs BF16 QLoRA Precision Ceiling on `Qwen3-4B` (`Untested Hypothesis`):** All Reason V1 runs used T4 NF4 + FP16 compute (with overflow skips). Fixing `grad_accum=16` and FP32 master LoRA weights (`F-06`) eliminates optimizer corruption, but whether 4-bit NF4 base quantization subtly blunts fine-grained numerical calibration compared to 16-bit BF16 LoRA on an L4 GPU remains an empirical question cleanly isolated by `H_LPC` (Outcome Profile 5).
