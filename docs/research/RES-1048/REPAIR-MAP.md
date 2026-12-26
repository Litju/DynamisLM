# DynamisLM Implementation-Ready Repair Map (RES-1048)

**Mission:** `RES-1048` · **Target Base:** `origin/main` (`b575d7f84a4b20b40b9e95f5e1401b4a81036e7b`)
**Machine-Readable Companion:** [`repair-ledger.json`](repair-ledger.json) (mechanically validated against repository paths and AST symbols by [`tests/test_res1048_forensic_reproductions.py`](../../../tests/test_res1048_forensic_reproductions.py)).

## Priority Definitions

- **P0 — Scientific Validity Blocker:** Invalidates experimental conclusions, admits corrupted scientific supervision, corrupts training/inference parity, or creates unidentifiable evaluation outcomes. **Must be resolved before any future Science, Reason V2, or Action V2 GPU run.**
- **P1 — High-Leverage Quality & Efficiency Upgrade:** Materially increases information gained per compute unit (CU), eliminates recurring corpus/review bottlenecks, or strengthens statistical power.
- **P2 — Useful Optimization / Hygiene:** Improves maintainability or secondary diagnostics without delaying the next decisive scientific experiment.

> [!IMPORTANT]
> **Historical Immutability Guarantee:** None of the repairs below rewrites historical artifacts, frozen B0/B1/B2 JSON receipts, `Serialization V3`, or `RES-71` scientific authority. Versioned modules or opt-in parameters (`v2` / `strict=True`) preserve byte-exact replay of all historical `RES-832`–`RES-1029` decisions.

---

## 1. Ranked Repair Summary

| ID | Priority | Component | File & Symbol | Core Defect | Effort | Research Payoff |
|---|---|---|---|---|---|---|
| **F-01** | **P0** | Science Numeric Verifier | `projects/science/quantities.py` (`_values`, `_classify`, `classify`, `unsupported`) | Trusts teacher-generated `question` numbers (`supplied`), strips all units & minus signs, whitelists broad constants, and exempts all untraced integers from rejection | 1.0 d | Stops unit/sign/range/integer hallucinations (`304 s -> J`, `-10..7 -> -10..10 ms`) from entering training |
| **F-02** | **P0** | Science Dimensional Checker | `projects/science/quantities.py` (`_Parser._number`, `_combine`, `_agrees`, `_derivation`) | Any dimensionless constant (`0.5`, `2`, `8` in $gt^2/8$) sets `loose=True` and disables dimensional checking (`0.3066 N` passes for jump height!); `_derivation` matches unsigned `abs()` across unlike units | 1.0 d | Restores sound dimensional analysis on all multi-factor scientific equations |
| **F-03** | **P0** | JATS Source Extraction | `projects/science/b2_raw.py` (`UNSUPPORTED`, `_supported_paragraph`, `passages`) | Drops all `<table-wrap>`, `<disp-formula>`, `<list>`, and **deletes entire paragraphs containing `<inline-formula>`** | 0.5 d | Recovers stripped equations, symbols, and cohort/reliability tables across the 45 OA papers |
| **F-04** | **P0** | Source Entailment & Fact Records | `projects/science/teacher_rows.py` (`support_spans`, `mechanical`, `to_row`) | 4-word lexical overlap (`support_spans`) passes direct contradictions; unconstrained free-form teacher Q&A invention lacks authoritative truth binding | 1.5 d | Replaces porous autonomous Q&A invention with verified `ScientificFactRecord`-bound multi-view supervision |
| **F-05** | **P0** | Prompt Style & Visibility Contract | `projects/science/teacher_prompts.py` (`TEACHER`, `_CLOSED`, `OPEN_KINDS`) & `b2_corpus.py` (`check_row`, `MIN_ANSWER_WORDS`) | Forces `200–400` list-free/heading-free words (compressing native `720–1006` tok `Qwen3-4B` reasoning) and hides study passages on empirical packets (`14/48` visibility failures) | 0.5 d | Eliminates style-compression prior (`RES-957`/`967` failure mode) and closed-evidence visibility paradox |
| **F-06** | **P0** | QLoRA Trainer & Batch RNG/EOS Parity | `projects/reason/conversation/worker.py` (`train`, `generate`) | Singleton `batch_size=1` unaccumulated updates + FP16 overflow skipped steps; `generate()` resets `torch.manual_seed(SEED)` every batch and omits secondary stop ID `151643` | 0.5 d | Stabilizes QLoRA optimization (`grad_accum=16`, zero skipped updates) and fixes batch-dependent RNG/EOS bugs |
| **F-07** | **P0** | Judge Calibration & Gate Metric | `projects/science/teacher_rows.py` (`controls`, `calibration`, `pilot_decision`) & `scoring.py` (`calibration_set`) | Single-span `controls-v3` (`5/48` miss) missed 48% of teacher errors; `scoring.py` calibrates `0` severe errors; gates raw teacher yield (`36/48`) instead of post-filter precision + human gold slice | 1.0 d | Anchors corpus admission and B3 evaluation on measured false-admission rate ($\le 5\%$) and Rogan–Gladen judge calibration |
| **F-08** | **P1** | B0 Numeric Screen Units | `projects/science/benchmark.py` (`_numeric_forms`, `numeric_present`) | Ignores declared `"unit"` on `24/29` numeric B0 items (`forms=((1.0, None),)`), crediting bare numbers attached to wrong units (`2.5 kg` for `2.5 m/s`) | 0.5 d | Eliminates unit-blind false passes in an opt-in `v1.1` B0 diagnostic scorer while keeping `v1.0` replay intact |
| **F-09** | **P1** | Checkpoint Screen Grounding | `projects/science/teacher_run.py` (`plan_packets`, `Gates.compute`) & `b2/b3-recovery-protocol.json` | Proposed `screen` role asks unverified `Qwen3-14B` to author calculation screen items; `b3-protocol.json` relies on validation NLL despite NLL falling on degraded adapters | 0.5 d | Replaces unverified teacher screen with deterministic LPC + retention + counterfactual behavioral veto |
| **F-10** | **P1** | $2 \times 2$ Evidence & LPC Runner | `projects/science/b1_run.py` / new `b3_run.py` | Existing B3 protocol omits Arm D (`Adapted + Evidence`) and a Learning-Positive Control (LPC), leaving knowledge storage vs. evidence utilization unidentifiable | 1.0 d | Enables full $2 \times 2$ (`Adaptation × Evidence`) + 4-stratum attribution inside one ~110-min T4 run |
| **F-11** | **P1** | Engine-Backed Fact Skeletons | `src/dynamislm/training_data/scientific_sft.py` -> new `projects/science/fact_records.py` | `RES-71`'s 81 qualified deterministic operations are unused in Science corpus construction | 1.0 d | Mechanically generates 100% calculation- and refusal-verified fact records across 5 of 9 domains |
| **F-12** | **P1** | Decouple Cross-Track Registry Hash Tests | `src/dynamislm/training_data/` & `projects/action/tests/` | Action tests hash all of `src/dynamislm/`, forcing temporary `RES-416` grant commits and test workarounds (`RES-960`, `RES-967`) for every internal training run | 0.5 d | Removes ceremony friction while keeping live exact-byte `authorize_training_bytes` fail-closed |
| **F-13** | **P2** | Plan File-Pin Scope | `projects/science/teacher_run.py` (`BOUND`) | Pins 28 files simultaneously, invalidating frozen plans on unrelated doc/comment/test-helper edits | 0.25 d | Scopes cryptographic plan binding strictly to runtime-executed code and input digests |
| **F-14** | **P2** | Linear & Archive Hygiene | Linear `RES-946`, `RES-948`, `RES-949`, `RES-1029` & `work/res-948-public-inference` | Closed Reason V1 leaves `RES-946/948/949` in Backlog and 4 `RES-948` reports unmerged on a local branch; `RES-1029` vs `RES-1031` states conflict | 0.25 d | Aligns roadmap state with actual terminal dispositions and preserves local-only `RES-948` reports |

---

## 2. Detailed Repair Specifications

### `F-01` [P0] — Enforce Signed, Unit-Aware Provenance on Both Questions and Answers (`projects/science/quantities.py`)

- **Severity & Scientific Impact:** **Critical (`P0`).** Directly allowed unit transmutations (`304–847 s -> J`), sign/interval corruptions (`-10..7 ms -> -10..+10 ms`), question-laundered decimals (`45/134` numbers in Pilot 2 admitted answers marked `supplied`), and fabricated integers (`"." not in n.text`) to pass deterministic admission.
- **Exact Repository Path:** [`projects/science/quantities.py`](../../../projects/science/quantities.py#L65-L689)
- **Relevant Functions / Constants:** `_NUMBER` (`L65`), `CONSTANTS` (`L527`), `_values` (`L570`), `classify` (`L617`), `_classify` (`L626`), `unsupported` (`L678`), and caller `mechanical` in [`projects/science/teacher_rows.py`](../../../projects/science/teacher_rows.py#L303).
- **Evidence Establishing the Problem:**
  1. `_NUMBER` omits leading `[-+]`, so `_values("-10 ms")` extracts `+10.0` with no unit.
  2. `_classify` builds `supplied` from `question` without checking `question` against `evidence`/`FactRecord`; `33.6%` (`45/134`) of numbers in Pilot 2 admitted answers matched `supplied`.
  3. `value <= 10` integer exemption (`L658`), unit-agnostic `CONSTANTS` (`5, 60, 90, 95, 99, 100, 1000`), and `if "." in n.text` in `unsupported()` (`L689`) exempt all untraced integers from mechanical rejection.
  4. Deterministically reproduced in `test_f01_unit_sign_question_laundering_and_integer_blindspot`.
- **Proposed Correction:**
  1. Add `extract_quantities(text: str) -> list[ParsedQuantity]` capturing `(shown, signed_value, si_value, unit_str, dim, is_percent, span)` by pairing signed number tokens (`(?<![\w.])[-+]?(?:\d...)`) with `read_unit()`.
  2. Require `_same_quantity(q_a, q_b)` to match **sign, SI magnitude within printed half-ULP, AND `dim`** whenever either occurrence carries a physical unit (a sourced value `304 s` with `dim=(0,0,1,0,0)` must **never** match `304 J` with `dim=(2,1,-2,0,0)`).
  3. **Eliminate self-supply laundering:** When `question` is model-authored (rather than an immutable `ScientificFactRecord`), run `classify_strict(question, allowed_sources=passage_or_fact_record)` **first**; any unsourced quantity in `question` fails `mechanical()` unless explicitly introduced by `_SUPPOSED` (`"suppose"`, `"for example"`) in a closed hypothetical problem. Only `passage_or_fact_record`-verified or explicitly hypothetical `question` quantities may populate `supplied` for `answer`.
  4. Restrict `CONSTANTS` to unit-compatible occurrences (e.g., `9.81` requires `m/s^2` or dimensionless local step; `95` is only a confidence level when followed by `%` or `"confidence"` / `"CI"`, never `95 kg` or `95 W`!) and reject **all** untraced united integers (`42 Hz`, `612 N`, `10 ms`) in `unsupported_strict()`, reserving integer exemption strictly for bare discourse ordinals (`1`–`3`, section steps) with no attached unit or sample-size noun (`n =`, `athletes`, `players`, `trials`).
  5. Keep legacy `classify()` / `unsupported()` intact for `RES-1029` `replay`; route prospective `FactRecord` admission through `classify_strict()` / `unsupported_strict()`.
- **Required Regression Tests:**
  - Reject `304 s -> 304 J`, `-10..7 ms -> -10..+10 ms`, hallucinated question decimals `2.84 s / 0.17 s`, fabricated united integers `42 Hz / 612 N`, and `95 kg` masquerading as a probability constant.
  - Accept valid unit conversions (`0.306 m` vs `30.6 cm`, `3.0 kW` vs `3000 W`), legitimate `95% CI`, and `9.81 m/s^2`.
- **Scientific Acceptance Evidence:** Zero false passes on all 4 confirmed Pilot 2 admitted errors and 100% pass rate on the 29 `B0` reference calculations written in full united prose.
- **Dependencies:** Coordinates with `F-02` in `quantities.py`.
- **Estimated Effort:** 1.0 engineer-day.
- **Expected Research Value:** Eliminates numerical/unit fabrication across all future supervision and evaluation screens.

---

### `F-02` [P0] — Fix Dimensionless-Constant `loose=True` Bypass in `equations()` and Unsigned Cross-Dimension `_derivation()` (`projects/science/quantities.py`)

- **Severity & Scientific Impact:** **Critical (`P0`).** Disables dimensional verification on virtually every real physics/biomechanics formula containing a pure number ($\frac{1}{2}mv^2$, $gt^2/8$, $2 f_{\max}$, $1.96\sqrt{2}\cdot\text{SEM}$, arithmetic means).
- **Exact Repository Path:** [`projects/science/quantities.py`](../../../projects/science/quantities.py#L160-L435) and [`L591-L614`](../../../projects/science/quantities.py#L591-L614)
- **Relevant Functions / Classes:** `Quantity` (`L97`), `_combine` (`L160`), `_Parser._number` (`L314`), `_agrees` (`L408`), `_derivation` (`L591`).
- **Evidence Establishing the Problem:**
  - CPU reproduction proves `quantities.equations("9.81 m/s^2 * (0.50 s)^2 / 8 = 0.3066 N")`, `"0.5 * 80 kg * (3.0 m/s)^2 = 360 s"`, `"(20 m + 10 m) / 2 = 15 kg"`, and `"2 * 50 Hz = 100 J"` all return `holds=True, reason=''`!
  - CPU reproduction proves `_derivation` classifies `-15.0 m/s` and `2.50 N*s` as `'derived'` from `25 athletes` and `10 Hz`.
  - Deterministically reproduced in `test_f02_dimensionless_constant_disables_equation_dimensions`.
- **Proposed Correction:**
  1. Separate **pure dimensionless scalar constants** (`dim=NONE, loose=False`) from **omitted-unit ambiguous factors**:
     - In multiplication and division (`*`, `/`), a bare number (`0.5`, `2`, `8`, `1.96`) is a **dimensionless scalar** (`dim=NONE, has_unit_term=left.has_unit_term or right.has_unit_term`) that scales `raw` and `si` **without tainting dimensional tracking**! Only when *zero* operands on the LHS carry a physical unit (`not left.has_unit_term`) is the LHS dimensionally unconstrained (`loose=True`).
     - In addition and subtraction (`+`, `-`), require `left.dim == right.dim` whenever *either* side has `dim != NONE` (so `20 m + 2` raises `MismatchError` while `(20 m + 10 m) / 2` has exact dimension `_dim(1)` = metres and rejects `= 15 kg` with `reason="dimension"`!).
  2. In `_derivation()`, require dimensional compatibility (`_combine` rules) and **signed** value matching (no `abs(result)` unless the sentence explicitly states `"magnitude"` / `"absolute difference"`).
- **Required Regression Tests:**
  - Assert `holds=False, reason="dimension"` on `9.81 m/s^2 * (0.50 s)^2 / 8 = 0.3066 N`, `0.5 * 80 kg * (3.0 m/s)^2 = 360 N`, `(20 m + 10 m) / 2 = 15 kg`, and `2 * 50 Hz = 100 J`.
  - Assert `holds=True` on `9.81 m/s^2 * (0.50 s)^2 / 8 = 0.3066 m` (and `= 30.66 cm`), `0.5 * 80 kg * (3.0 m/s)^2 = 360 J`, and `1.96 * sqrt(2) * 1.5 cm = 4.16 cm`.
  - Assert `_derivation` rejects `25 athletes` and `10 Hz` -> `-15.0 m/s` or `2.50 N*s`.
- **Scientific Acceptance Evidence:** 100% rejection of dimensionally invalid adversarial physics mutations across all 9 domains.
- **Dependencies:** `F-01`.
- **Estimated Effort:** 1.0 engineer-day.
- **Expected Research Value:** Provides a genuinely sound lightweight dimensional/arithmetic verifier reusable across Science, Reason, and evaluation screens.

---

### `F-03` [P0] — Preserve JATS `<inline-formula>`, `<disp-formula>`, `<table-wrap>`, and `<list>` in Raw Corpus Extraction (`projects/science/b2_raw.py`)

- **Severity & Scientific Impact:** **Critical (`P0`).** Silently amputated mathematical formulas, variable definitions, statistical results (`<inline-formula>p &lt; 0.05</inline-formula>`), and study tables from the 45 OA JATS publications before split coverage measurement and teacher windowing.
- **Exact Repository Path:** [`projects/science/b2_raw.py`](../../../projects/science/b2_raw.py#L53-L115)
- **Relevant Functions / Constants:** `UNSUPPORTED` (`L53`), `INLINE` (`L67`), `passages` (`L88`), `_supported_paragraph` (`L121`).
- **Evidence Establishing the Problem:**
  - `b2_raw.passages()` drops `<disp-formula>`, `<table-wrap>`, and `<list>` tags at section level (`only elif child.tag in ("p", "sec")`), and `_supported_paragraph()` returns `False` (`value = ""`) whenever any `<inline-formula>` appears inside `<p>`.
  - Deterministically reproduced on synthetic JATS in `test_f03_b2_raw_drops_formulas_and_tables`.
- **Proposed Correction:**
  1. Introduce versioned `passages_v2(xml: bytes, pmcid: str)` (keeping v1 `passages()` intact so `RES-1029` PR #118/`split-v3` historical byte-replays continue to pass!).
  2. Convert `<inline-formula>` and `<disp-formula>` cleanly: extract `<tex-math>` (stripping LaTeX document preambles to clean `$...$`) when present, falling back to normalized MathML (`<mml:math>`) / plain text (`_flat`) rather than dropping the paragraph!
  3. Render `<table-wrap>` using `b2_corpus._table()` (pipe-delimited header/rows + caption + footnotes, tagged `kind="table"`) and `<list>` items (`- item`) inline or as structured blocks.
  4. Re-measure token supply on `split-v3`'s 45 publications under `passages_v2` (preserving the frozen `split-v3` publication-to-role assignments so no held-out source crosses roles!).
- **Required Regression Tests:**
  - Verify paragraphs with `<inline-formula><tex-math>` and `<mml:math>`, standalone `<disp-formula>`, `<table-wrap>`, and `<list>` are preserved in `passages_v2` while `passages` v1 byte hashes remain unchanged.
  - Re-run `b2_recovery_screen` over `passages_v2` outputs and concatenated windows to ensure zero contamination leakage across newly recovered math/table passages.
- **Scientific Acceptance Evidence:** Token and equation recovery audit across the 45 `split-v3` articles showing quantitative equations and cohort tables restored without role leakage.
- **Dependencies:** None.
- **Estimated Effort:** 0.5 engineer-day.
- **Expected Research Value:** Unlocks the quantitative core of the already rights-cleared 45-article OA corpus at zero GPU cost.

---

### `F-04` [P0] — Replace Autonomous Teacher Q&A Invention & Tautological `support_spans` with Verified `ScientificFactRecord` Supervision (`projects/science/teacher_rows.py`, new `projects/science/fact_records.py`)

- **Severity & Scientific Impact:** **Critical (`P0`).** `support_spans()` passed contradictory/invented claims (`0/48` rejections), and unconstrained teacher Q&A invention failed twice (`12/48` and `27/48` with `13/27` admitted rows disputed on second reading).
- **Exact Repository Path:** [`projects/science/teacher_rows.py`](../../../projects/science/teacher_rows.py#L194-L320) -> new `projects/science/fact_records.py`
- **Relevant Functions / Contracts:** `support_spans` (`L194`), `to_row` (`L208`), `mechanical` (`L283`).
- **Evidence Establishing the Problem:**
  - `support_spans` slices sentences from `passage` based on 4 shared 4-letter words, making `b2_corpus.check_row` quote presence tautological (`test_f04_support_spans_tautological_on_contradiction`).
  - Unconstrained 14B Q&A invention conflates *truth discovery* with *prose verbalization*.
- **Proposed Correction:**
  1. Define a typed, JSON-schema-validated `ScientificFactRecord` contract (`projects/science/fact_records.py`) where every concept/source unit specifies **before any prose generation**:
     - `record_id`, `domain`, `lineage_group`, `split_role` (`train` / `validation` / `test`), `origin_type` (`JATS_SOURCE_BOUND` or `ENGINE_DETERMINISTIC`), and `evidence_applicability` (`SCIENTIFIC_CONSTITUTION_V2` enum);
     - `source_anchor` (`pmcid`, `xml_sha256`, exact verbatim `evidence_passage`, and atomic `verified_claims` each bound to an exact verbatim substring of `evidence_passage` + explicit polarity/direction);
     - `quantities` (exact list of `{role, sign, value, unit, dim}` verified in `evidence_passage` or computed by an explicit registered `dynamislm` / `fact_records` deterministic function);
     - `applicability_boundary` (`population`, `protocol`, `device`, `non_comparable_foil`, `max_supported_claim_level`);
     - `counterfactual_pivot` (exact single premise change and resulting flipped decision/direction/refusal).
  2. Render **four multi-perspective supervision views** per `ScientificFactRecord` (closed-book general concept/mechanism, quantitative calculation, counterfactual twin, and RAFT-style open-book evidence reading + non-comparable distractor critique)—**never asking closed-book recall of single-study trivia**.
  3. Enforce deterministic post-verbalization verification: every required quantity `(sign, value, unit, dim)`, equation (`F-02`), negation/direction polarity, and exclusion screen (`RES-417` + 17 unseen B0 cues) must match the input `ScientificFactRecord`.
- **Required Regression Tests:**
  - Reject any `ScientificFactRecord` whose verbatim quote is absent from `passage`, whose computed output differs from its deterministic function, or whose verbalized answer introduces an undeclared quantity, flips polarity, or violates `dim`.
- **Scientific Acceptance Evidence:** Stratified human audit of 48 constructed rows demonstrating $\ge 95\%$ scientific accuracy and $0\%$ severe errors before any student training grant is requested.
- **Dependencies:** `F-01`, `F-02`, `F-03`.
- **Estimated Effort:** 1.5 engineer-days.
- **Expected Research Value:** Permanently breaks the autonomous-teacher bottleneck while guaranteeing source/engine provenance and multi-perspective extractability (Allen-Zhu & Li, 2024; Yang et al., 2025).

---

### `F-05` [P0] — Remove Artificial Answer-Compression & Markdown Bans and Fix Closed-Book Study-Visibility Rules (`projects/science/teacher_prompts.py`, `projects/science/b2_corpus.py`)

- **Severity & Scientific Impact:** **Critical (`P0`).** Mandating `200–400` words with no headings and no bullet lists (`teacher_prompts.py:82`, `b2_corpus.py:348`) forces an unnatural formatting/length prior onto `Qwen3-4B-Instruct-2507` (repeating the `RES-957`/`RES-967` degradation mechanism), while hiding study passages on empirical questions caused `14/48` Pilot 2 rejections.
- **Exact Repository Path:** [`projects/science/teacher_prompts.py`](../../../projects/science/teacher_prompts.py#L62-L98) and [`projects/science/b2_corpus.py`](../../../projects/science/b2_corpus.py#L84-L85) / [`L344-L349`](../../../projects/science/b2_corpus.py#L344-L349)
- **Relevant Functions / Constants:** `_CLOSED`, `_OPEN`, `TEACHER`, `OPEN_KINDS` (`teacher_prompts.py`); `MIN_ANSWER_WORDS`, `MAX_ANSWER_WORDS`, `check_row` (`b2_corpus.py`).
- **Evidence Establishing the Problem:**
  - `B1` (`RES-1028`) measured untouched `Qwen3-4B-Instruct-2507` median lengths of `720` tokens (max `1,989`) closed-book and `1,006` tokens (max `2,863`) with evidence, using structured headings and lists.
  - `RES-957` and `RES-967` proved target compression degrades `Qwen3-4B` accuracy and causes 87% length collapse.
  - Pilot 2 accepted `17/20` (`85.0%`) `open=True` packets vs `10/28` (`35.7%`) `open=False` packets.
- **Proposed Correction:**
  1. **Rule of Evidence Visibility:** Any supervision view anchored to a *specific empirical study's cohort, protocol, or reported statistics* MUST use `open=True` (showing the passage, or passage + distractor, in the user turn). Closed-book views (`open=False`) are restricted strictly to **portable domain laws, mechanisms, equations, and methodological principles** where every required premise/number is self-contained in the user prompt.
  2. **Native Distribution Alignment:** In `check_row_v2`, permit clean Markdown structure (headings, numbered derivations, bulleted applicability conditions) and widen word bounds to `150–1,400` words (`~220–2,000` tokens, matching `B1`'s native distribution without artificial padding or truncation), removing the `200 to 400 words. No headings and no bullet lists` mandate.
- **Required Regression Tests:**
  - Verify `check_row_v2` accepts well-structured multi-section scientific answers (`700–1,200` tokens) while still rejecting brevity demands (`BREVITY`), raw control tokens (`<|im_end|>`), and verbatim $\ge 25$-word copying outside explicitly quoted open-book citations.
- **Scientific Acceptance Evidence:** Token-length and structural distribution audit of `FactRecord-SFT` targets confirming median completion length within `[0.75×, 1.35×]` of untouched `Qwen3-4B` native `B1` responses (`~540–970` tokens).
- **Dependencies:** `F-04`.
- **Estimated Effort:** 0.5 engineer-day.
- **Expected Research Value:** Prevents catastrophic chain-of-thought compression and style overwrite during SFT.

---

### `F-06` [P0] — Repair QLoRA Gradient Accumulation, Mixed-Precision Stability, Per-Slot RNG, and Dual Stop-Token Parity (`projects/reason/conversation/worker.py`)

- **Severity & Scientific Impact:** **High–Critical (`P0`).** `worker.py` is the shared trainer/generator planned for `Science B3` (`RES-1027` table, `b3-protocol.json`). Its unaccumulated `batch_size=1` updates inject high gradient variance, `fp16=True` loss scaling repeatedly skipped updates (`RES-957`, `RES-960`, `RES-967`), `generate()` resets `torch.manual_seed(SEED)` on every batch (`L85`), and `eos_token_id` omits `151643` (`L92`).
- **Exact Repository Path:** [`projects/reason/conversation/worker.py`](../../../projects/reason/conversation/worker.py#L61-L270) (or dedicated `projects/science/student_worker.py` so historical Reason replays never shift).
- **Relevant Functions:** `generate` (`L61`), `train` (`L165`), `load` (`L39`).
- **Evidence Establishing the Problem:**
  - `worker.py:85` calls `torch.manual_seed(SEED)` inside `for start in range(0, len(rows), batch_size):`, coupling sampling streams to `batch_size` and batch ordering.
  - `worker.py:92` passes `eos_token_id=tokenizer.eos_token_id` (`151645` only), whereas `Qwen3-4B-Instruct-2507`'s `generation_config.json` registers `[151645, 151643]` (documented in `RES-960` §Native termination).
  - `worker.py:203–215` lacks `gradient_accumulation_steps` (defaulting to `1`) and experienced FP16 overflow skips in 3 consecutive runs.
- **Proposed Correction:**
  1. Create `projects/science/student_worker.py` (leaving `projects/reason/conversation/worker.py` byte-untouched for Reason V1 historical archive integrity):
     - Reuse `recovery_decode.py` / `b1_remote.py` for **all** student inference so Arm A (`B1`) and Arm B/D (`B3`) share **100% identical per-slot RNG streams (`seed * 1000 + pos`), identical dual stop-ID handling (`[151645, 151643]`), and identical KV-cache decoding**!
     - Set default QLoRA optimization to **effective batch size `16`** (`per_device_train_batch_size=1, gradient_accumulation_steps=16` so variable-length `2,048`–`3,072` token sequences never pad-waste VRAM on T4 while averaging gradients across 4 diverse concept clusters per step!), `warmup_ratio=0.10`, `lr=5e-5` cosine, `weight_decay=0.01`, `max_grad_norm=1.0`, and cast trainable LoRA weights + loss reduction cleanly (or check T4 BF16 emulation vs FP32 master gradients with conservative initial `GradScaler(init_scale=2**12)`) so `skipped_updates == 0` is enforced as a hard post-train invariant (`skipped == 0`).
- **Required Regression Tests:**
  - CPU tiny-model test verifying `gradient_accumulation_steps=16` produces exact expected update count `ceil(N / 16) * epochs`, assistant-only loss mask + EOS (`audit_supervision`), `skipped_updates == 0`, frozen base digest invariance, and identical decoded tokens between `b1_remote` and `student_worker` inference at batch sizes 1 vs 4.
- **Scientific Acceptance Evidence:** Zero train/serve decoding drift between B1 and B3 arms, and smooth finite gradient norms with zero skipped optimizer steps.
- **Dependencies:** None.
- **Estimated Effort:** 0.5 engineer-day.
- **Expected Research Value:** Eliminates silent train/serve and Arm-A/Arm-B inference confounds and stabilizes small-corpus QLoRA updates.

---

### `F-07` [P0] — Replace Single-Span / Cross-Topic Judge Calibration and Yield Gating with Stratified Human Gold Calibration & Rogan–Gladen Bias Correction (`projects/science/scoring.py`, `projects/science/teacher_rows.py`)

- **Severity & Scientific Impact:** **Critical (`P0`).** Without human-anchored severe-error and naturalistic-error calibration, AI judges both admitted corrupted training data (`gpt-oss-20b` `13/27` false admissions) and introduced unquantified style/ambiguity bias in model evaluation (`22/134` `AMBIGUOUS` in `B1`; `33/48 -> 6/48` V2-to-V3 shift in `RES-948`).
- **Exact Repository Path:** [`projects/science/scoring.py`](../../../projects/science/scoring.py#L276-L319) and [`projects/science/teacher_rows.py`](../../../projects/science/teacher_rows.py#L387-L475)
- **Relevant Functions:** `calibration_set`, `calibrate`, `summarize` (`scoring.py`); `pilot_decision`, `controls`, `calibration` (`teacher_rows.py`).
- **Evidence Establishing the Problem:**
  - `scoring.py:276–300` (`calibration_set`) tests only concatenated `item.key_points` vs cross-group `donor.key_points` (`test_f07_b0_calibration_omits_severe_error_controls`), explicitly lacking any within-topic severe-error control.
  - `pilot_decision` (`teacher_rows.py:387`) gates on raw generation count (`36/48`, `8/12`) rather than post-filter precision.
- **Proposed Correction:**
  1. **Corpus Admission Gate (Precision-First, Not Raw-Yield-First):** Retire `PILOT_ACCEPTED = 36/48` raw-yield gating. Filter candidate verbalizations deterministically (`F-01`–`F-05`); require domain coverage floors *after* filtering; and require a **blind human audit (owner/domain scientist, 30–45 minutes total)** on a stratified random sample of **36–48 post-filter rows** with hard gate: **$\ge 95\%$ factual/methodological accuracy ($\le 2/48$ minor issues) and $0/48$ severe errors**.
  2. **Evaluation Judge Calibration & Uncertainty (`scoring_v2`):**
     - Augment `calibration_set` with **48 naturalistic within-question severe-error foils** (drawn from `B1` adjudicated severe error patterns: sign inversion, missing $\sqrt{2}$ in MDC, unbridged method pooling, causal overclaim, wrong unit) + **32 human-graded anchor replies** stratified across conditions and lengths.
     - Require each evaluation judge to achieve Youden's index $J = \hat{q}_1 + \hat{q}_0 - 1 \ge 0.70$ and severe-error sensitivity $\ge 0.85$ on the human/planted anchor set.
     - Report both the raw `B1`-compatible lower-bound count (`both_agree_correct`, preserving 100% continuity with `RES-1028`) **and** the Rogan–Gladen / Prediction-Powered Inference (PPI) bias-corrected accuracy & paired difference interval using the human-graded anchor slice!
- **Required Regression Tests:**
  - Unit tests for Youden's $J$ gate, within-topic severe-error control rejection, and Rogan–Gladen / PPI paired cluster-bootstrap confidence intervals (including degenerate-$J$ fail-closed refusal).
- **Scientific Acceptance Evidence:** Calibrated judge sensitivity/specificity report against a human-signed 32-reply gold anchor slice.
- **Dependencies:** None.
- **Estimated Effort:** 1.0 engineer-day (+ ~45 min owner/scientist anchor grading).
- **Expected Research Value:** Upgrades DynamisLM evaluation from unanchored AI-grading-AI to publication-grade calibrated statistical inference.

---

### `F-08` [P1] — Enforce Unit Patterns on All 29 Numeric B0 Items in Opt-In Scorer v1.1 (`projects/science/benchmark.py`)

- **Severity & Scientific Impact:** **Moderate–High (`P1`).** In `24/29` numeric `B0` items, `base_unit` is unset (`None`) and `"unit"` is ignored, so `numeric_present()` passes wrong-unit numbers (`2.5 kg` for `2.5 m/s`).
- **Exact Repository Path:** [`projects/science/benchmark.py`](../../../projects/science/benchmark.py#L130-L157) and [`L310-L348`](../../../projects/science/benchmark.py#L310-L348)
- **Relevant Functions:** `numeric_present`, `_numeric_forms`.
- **Evidence Establishing the Problem:** Reproduced on CPU (`test_f08_benchmark_numeric_present_ignores_declared_unit_on_24_of_29_items`).
- **Proposed Correction:** Keep `VERSION = "science-b0-benchmark/1.0.0"` frozen for `B1` byte-exact replay; add opt-in `strict_units: bool = True` in `scoring_v2` mapping every declared `"unit"` in `groups.json` (`"m/s"`, `"m"`, `"W"`, `"N"`, `"%"`, `"Hz"`, etc.) through `quantities.read_unit()` / compiled unit regexes when `base_unit is None`, and report `v1.0` alongside `v1.1` on `B1` + `B3` simultaneously.
- **Required Regression Tests:** Verify all 29 `B0` items reject wrong-unit distractors (`kg` for `m/s` or `W`) under `strict_units=True` while accepting valid SI and scaled unit aliases (`cm`, `kW`, `ms`, `L/min`), and verify `B1` `v1.0` manifest digest stays identical.
- **Scientific Acceptance Evidence:** Side-by-side rescore of sealed `B1` (`23/29` closed-book, `12/14` evidence) under `strict_units=True`.
- **Dependencies:** `F-01`.
- **Estimated Effort:** 0.5 engineer-day.
- **Expected Research Value:** Removes numeric false positives on `83%` of quantitative benchmark items at zero GPU cost.

---

### `F-09` [P1] — Replace Unverified Teacher-Authored Behavioral Screen & NLL Veto with Deterministic LPC + Counterfactual Screen (`projects/science/teacher_run.py`, `b3_run.py`)

- **Severity & Scientific Impact:** **High (`P1`).** `teacher_run.py:135` (`only=("calculation",) if role == "screen"`) delegates checkpoint-screen authoring to the unverified teacher, and `b3-protocol.json` gates checkpoints on validation NLL even though NLL fell in every degraded Reason run (`RES-947`, `RES-957`, `RES-967`).
- **Exact Repository Path:** [`projects/science/teacher_run.py`](../../../projects/science/teacher_run.py#L127-L143) & [`projects/science/b2/b3-recovery-protocol.json`](../../../projects/science/b2/b3-recovery-protocol.json)
- **Relevant Functions / Contracts:** `plan_packets` (`teacher_run.py`); `checkpoint_screen` (`b3` protocol).
- **Evidence Establishing the Problem:** Direct inspection of `teacher_run.py:135` and negative NLL-vs-accuracy correlation across `RES-947`/`957`/`967`.
- **Proposed Correction:** Build the checkpoint veto screen deterministically from `split-v3` `screen`-role `ScientificFactRecord`s (16 paired quantitative + counterfactual items = 32 deterministic checks) + the 24 `B0` deterministic retention probes + a minimum output-length ratio check (`median_tokens(B) >= 0.70 * median_tokens(A)`), using validation NLL purely as a divergence diagnostic (veto only on NaN/explosion, never treating NLL decrease as positive evidence).
- **Required Regression Tests:** Test that an adapter with lower NLL but `<0.70` length ratio or $>2$ retention losses or counterfactual collapse is deterministically vetoed before full grading.
- **Scientific Acceptance Evidence:** 100% deterministic CPU-gradable checkpoint veto requiring zero AI judge calls during GPU allocation.
- **Dependencies:** `F-04`, `F-06`.
- **Estimated Effort:** 0.5 engineer-day.
- **Expected Research Value:** Fast, deterministic checkpoint screening that directly catches `RES-957`/`967` failure modes in <4 minutes.

---

### `F-10` [P1] — Upgrade B3 Runner to Execute the $2 \times 2$ (`Adaptation × Evidence`) Factorial + 4-Stratum Generalization Readout (`projects/science/b1_run.py` -> `projects/science/b3_run.py`)

- **Severity & Scientific Impact:** **High (`P1`).** Current `b3-protocol.json` evaluates `{A closed, B closed, C open}`, omitting `D` (`Adapted + Evidence`, 38 requests) and a Learning-Positive Control (LPC), making it impossible to separate *failure to store facts in weights* from *improvement in evidence-grounded scientific reasoning*.
- **Exact Repository Path:** [`projects/science/b1_run.py`](../../../projects/science/b1_run.py) -> new `projects/science/b3_run.py`
- **Relevant Functions:** Plan builder, remote batch runner, and paired cluster-bootstrap analyzer.
- **Evidence Establishing the Problem:** `B1` (`RES-1028`) showed untouched evidence access (`C`) reached only `19/38` (`16/30` non-verbatim) with `9/38` severe errors; omitting `D` leaves evidence-utilization learning unobserved despite costing only ~6.5 minutes on a T4.
- **Proposed Correction:** Implement `projects/science/b3_run.py` reusing `campaign.py` and `b1_remote.py`/`student_worker.py` to execute and score: (1) 24 LPC probes (12 taught concepts × {paraphrase, counterfactual}), (2) 36 source-disjoint non-bank `split-v3` validation/test items (18 pairs), (3) 96 closed-book B0 items (`62` exposed-concept + `34` unseen-concept), (4) 38 open-book B0 evidence items (`Arm D`), and (5) 24 retention probes, reporting paired cluster-bootstrap CIs for `B - A` (parametric knowledge), `C - A` (raw retrieval), `D - C` (learned evidence utilization), and `(D - C) - (B - A)` (synergy).
- **Required Regression Tests:** Synthetic end-to-end CPU dry-run verifying exact prompt parity with `B1` on all 158 shared requests, per-slot seed parity, and exact $2 \times 2$ cluster-bootstrap estimators.
- **Scientific Acceptance Evidence:** Identifiable attribution across all 8 possible experimental outcome profiles (see [`NEXT-EXPERIMENT-PROTOCOL.md`](NEXT-EXPERIMENT-PROTOCOL.md)).
- **Dependencies:** `F-06`, `F-07`, `F-09`.
- **Estimated Effort:** 1.0 engineer-day.
- **Expected Research Value:** Doubles the scientific hypotheses resolved per T4 allocation for <0.35 CU marginal cost.

---

### `F-11` [P1] — Connect `RES-71` Qualified Scientific Engines to `FactRecord` Construction (`projects/science/fact_records.py`)

- **Severity & Scientific Impact:** **Moderate–High (`P1`).** Leaves `81` `IMPLEMENTED` deterministic operations and `19` refusal contracts in `src/dynamislm/` unused during Science supervision construction.
- **Exact Repository Path:** [`src/dynamislm/qualification/`](../../../src/dynamislm/qualification/) & [`src/dynamislm/training_data/scientific_sft.py`](../../../src/dynamislm/training_data/scientific_sft.py) -> `projects/science/fact_records.py`
- **Relevant Functions:** `build_registered_operation_inventory()`, `authorize_analysis()`, CMJ / Strength / Field-Testing / External-Load / Longitudinal-Statistics modules.
- **Evidence Establishing the Problem:** Inventory audit (§3.3 of [`ROOT-CAUSE-AUDIT.md`](ROOT-CAUSE-AUDIT.md)) shows 5 of 9 Science domains have exact registered Python authority that eliminates numerical/refusal authoring error.
- **Proposed Correction:** Add an engine-backed `FactRecord` builder that invokes `RES-71` operations and `RES-69/70` comparability/claim-authority checks on synthetic parameter draws (strictly excluding the 17 held-out B0 concept groups in `concept-split.json` and disjoint from `references.py` B0 benchmark input tuples) to generate ~30–35 deterministic `ENGINE_DETERMINISTIC` fact clusters alongside ~55–65 `JATS_SOURCE_BOUND` literature clusters.
- **Required Regression Tests:** Verify every `ENGINE_DETERMINISTIC` `FactRecord` calls an `IMPLEMENTED` or registered-refusal path in `build_registered_operation_inventory()`, shares zero parameter tuples with `bank/groups.json`, and respects `concept-split.json` unseen groups.
- **Scientific Acceptance Evidence:** Deterministic replay of all engine-backed `FactRecord` calculations and refusal codes on CPU.
- **Dependencies:** `F-04`.
- **Estimated Effort:** 1.0 engineer-day.
- **Expected Research Value:** Supplies zero-hallucination quantitative and refusal-boundary supervision across biomechanics, strength/VBT/IMTP, field testing, external load, and comparability.

---

### `F-12` [P1] — Decouple Action Package-Wide Source Hash Assertions from `RES-416` Grant Provisioning (`src/dynamislm/training_data/`)

- **Severity & Scientific Impact:** **Moderate (`P1`).** Two historical Action tests hash every `.py` file under `src/dynamislm/`, colliding with `RES-416` trust-commitment updates (`RES-960` §Third amendment had to add grant-specific test exceptions and post-run grant-removal PR commits!).
- **Exact Repository Path:** [`src/dynamislm/training_data/admission.py`](../../../src/dynamislm/training_data/) & [`registries/training_authority.json`](../../../registries/training_authority.json)
- **Relevant Functions / Contracts:** `_REGISTRY_COMMITMENT` in `dynamislm.training_data` vs `scientific_sft.authority_identity()`.
- **Evidence Establishing the Problem:** Documented in `RES-960-VERIFIER-GUIDED-RECOVERY.md` (`L165–170`) and `RES-967` closeout commits (`b4dbc25` -> `252c156`).
- **Proposed Correction:** Read the provisioned commitment hash from a dedicated single-purpose module (`registries/` commitment file pinned in `.repo-policy/noncode-inventory.tsv` as `authority`, or narrow `scientific_sft.authority_identity()` to scientific-engine packages excluding `training_data` grant pins) while preserving **100% of `authorize_training_bytes` fail-closed Git-HEAD + reviewed-PR commitment security**.
- **Required Regression Tests:** Verify `authorize_training_bytes` still rejects working-tree edits, unprovisioned grants, revoked grants, and test credentials while Action engine-identity tests remain invariant across reviewed `RES-416` grant additions/revocations.
- **Scientific Acceptance Evidence:** Clean single-commit grant provisioning and revocation without cross-track test hacks.
- **Dependencies:** None (requires governance/authority review flag `YES` on its dedicated PR).
- **Estimated Effort:** 0.5 engineer-day.
- **Expected Research Value:** Cuts 1–2 redundant administrative commits and full CI cycles from every training mission.

---

### `F-13` [P2] — Scope Campaign Plan File-Bindings Strictly to Executed Worker & Input Digests (`projects/science/teacher_run.py`)

- **Severity & Scientific Impact:** **Low (`P2`).** `teacher_run.py:56–85` (`BOUND`) hashes 28 repository files, blocking replay/dispatch if a docstring or offline helper changes.
- **Exact Repository Path:** [`projects/science/teacher_run.py`](../../../projects/science/teacher_run.py#L56-L90)
- **Proposed Correction:** In `b3_run.py`, bind the plan digest strictly to (a) the exact `dispatch.tar` payload SHA-256, (b) exact input corpus/grant/protocol SHA-256s, and (c) scorer module SHA-256.
- **Required Regression Tests:** Verify altering a dispatched worker byte or input JSONL fails `check_plan`, while editing unrelated offline reports does not.
- **Estimated Effort:** 0.25 engineer-day.
- **Expected Research Value:** Prevents false plan-invalidation restarts.

---

### `F-14` [P2] — Reconcile Orphaned Linear States and Archive Unmerged `RES-948` Branch Reports

- **Severity & Scientific Impact:** **Low (`P2`).** Reduces roadmap confusion.
- **Exact Repository Path / Entities:** Local branch `work/res-948-public-inference` (`35c9d1c3`) & Linear issues `RES-946`, `RES-948`, `RES-949`, `RES-1029`, `RES-1030`, `RES-1031`.
- **Evidence Establishing the Problem:** `RES-950` closed Reason V1 `NO_CANDIDATE`, yet Linear `ListIssues` shows `RES-946`, `RES-948`, and `RES-949` still in `Backlog` with high priority, and `RES-1031` is `Done` (`INCOMPLETE`) while `RES-1029` remains `In Progress`.
- **Proposed Correction:** See exact Linear reconciliation table in [`RESEARCH-METHODOLOGY.md` §4.5](RESEARCH-METHODOLOGY.md).
- **Required Regression Tests:** N/A (operational roadmap reconciliation).
- **Estimated Effort:** 0.25 engineer-day.
- **Expected Research Value:** Single clean source of truth in Linear and Git.

---

## 3. Smallest Coherent Implementation Campaign ("Minimum Viable Repair Slice")

Do **not** rewrite the repository. The following existing components are sound and reused as-is:
- `src/dynamislm/*` (`RES-34`–`RES-71` deterministic scientific engines, population/comparability/claim authority, `RES-416`/`RES-417` exact-byte admission and overlap DP).
- `projects/science/b2_split.py`, `split-v3.json`, `lineage-v3.json`, `concept-split.json`, `retention.py` (`retention-v2.json` human-authored Apache-2.0 OASST1 prompts).
- `projects/science/benchmark.py` (`B0` bank) and sealed `RES-1028` `B1` baseline replies (`Arm A` and `Arm C`).
- `projects/science/campaign.py` and `projects/reason/conversation/recovery_colab.py` (verified Colab T4 transport, independent billing watchdog, and hash-chained ledger).

### Recommended 2-PR Implementation Sequence (~5.5 Engineer-Days Total, Zero GPU Needed Until Ready)

1. **PR 1 — Deterministic Science Verification & JATS Recovery (`F-01`, `F-02`, `F-03`, `F-08`; ~3.0 days, CPU-only):**
   - Repair signed/united quantity provenance and equation dimensionality in `quantities.py` (`strict` entrypoints preserving `RES-1029` replay).
   - Add formula- and table-preserving `passages_v2` in `b2_raw.py` over the frozen 45-paper `split-v3` roles.
   - Add `strict_units=True` `v1.1` diagnostic rescore in `benchmark.py`/`scoring.py` and rescore sealed `B1` offline.
2. **PR 2 — `FactRecord` Multi-Perspective Corpus Builder, Calibrated Judge, & Repaired `B3` $2 \times 2$ Runner (`F-04`, `F-05`, `F-06`, `F-07`, `F-09`, `F-10`, `F-11`; ~3.5 days):**
   - Implement `projects/science/fact_records.py` (JATS-bound + `RES-71` engine-backed `ScientificFactRecord`s across 4 multi-perspective views, native length/markdown preservation).
   - Implement `projects/science/student_worker.py` (`gradient_accumulation_steps=16`, zero skipped updates, `b1_remote`-identical per-slot RNG and dual stop IDs).
   - Implement `scoring_v2` (48 severe-error foils + 32 human-graded anchor calibration + Rogan–Gladen/PPI estimator) and `b3_run.py` ($2 \times 2$ `Adaptation × Evidence` + LPC + deterministic screen).
