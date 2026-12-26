# DynamisLM Scientific Learning Architecture and Research Methodology Redesign (RES-1048)

**Mission:** `RES-1048` · **Repository:** `Litju/DynamisLM` · **Audited Baseline:** `b575d7f84a4b20b40b9e95f5e1401b4a81036e7b`
**Companion Reports:** [`ROOT-CAUSE-AUDIT.md`](ROOT-CAUSE-AUDIT.md) · [`REPAIR-MAP.md`](REPAIR-MAP.md) · [`NEXT-EXPERIMENT-PROTOCOL.md`](NEXT-EXPERIMENT-PROTOCOL.md)

---

## 1. Independent Primary AI Research Literature Review

A recurring failure mode in applied LLM projects is importing training recipes from billion-token frontier labs (`70B+` dense models, `10B–100B` domain tokens, hundreds of H100s) into a `3B–4B` parameter, `<1M` domain-token, single-T4 resource regime without checking scaling thresholds. Below we synthesize primary empirical research across all 17 methodological areas relevant to DynamisLM and translate each result strictly to our regime (`Qwen3-4B-Instruct-2507`, `4.0B` parameters, `45` rights-verified OA JATS papers yielding `~162k` v1 / `~260k–340k` v2 tokens, `81` `RES-71` deterministic scientific operations, and `<15 CU` per experimental campaign).

### 1.1 Primary Literature Synthesis Matrix

| Domain | Primary Studies | Experimental Regime (Models & Data) | Core Empirical Finding | Limitations of Primary Work | Applicability to DynamisLM (`~4B`, `<500k` OA tokens, single T4) | Unresolved Questions for DynamisLM |
|---|---|---|---|---|---|---|
| **Domain- & Task-Adaptive Pretraining (DAPT / TAPT)** | Gururangan et al., *Don't Stop Pretraining* (ACL 2020); Cheng et al., *AdaptLLM* (ICLR 2024) | RoBERTa-base (`125M`) on `2.5B–7.6B` domain tokens (DAPT) & `10k–100k` task docs (TAPT); LLaMA-7B (`7B`) on `2B–8B` biomed/finance reading-comprehension tokens | Continued pretraining on in-domain text improves downstream tasks, and converting raw corpora into reading-comprehension turns (*AdaptLLM*) beats raw causal LM CPT on generative 7B models | DAPT/AdaptLLM rely on **billions** of domain tokens and full-parameter updates; raw causal CPT on `<1M` tokens overfits surface phrasing and degrades instruction chat formatting | **Raw DAPT is non-viable** at `~250k` tokens (`<0.03%` of standard DAPT scale). However, **TAPT / AdaptLLM reading-comprehension framing** directly informs turning our 45 OA papers into multi-turn evidence-reading supervision rather than raw document completion | How much out-of-distribution sports-science transfer comes from reading-comprehension adaptation vs. closed-book parametric memorization at `4B`? |
| **Knowledge Storage, Multi-Exposure & Synthetic CPT** | Allen-Zhu & Li, *Physics of Language Models Part 3.1 & 3.2* (ICML 2024); Yang et al., *Synthetic Continued Pretraining (EntiGraph)* (ICLR 2025) | GPT-2 / LLaMA architectures (`124M–8B`), controlled bio/fact corpora (`1k–100k` entities) and small specialized text corpora (`~1M` source tokens expanded `10×–50×`) | **Crucial law:** Models trained on a fact in only 1–2 surface forms memorize text (`val NLL` drops) **without** being able to extract or manipulate the fact in downstream Q&A! Reliable extraction requires **multi-perspective augmentation** (`5–20` diverse views/relations per entity). *EntiGraph* shows expanding a small `~1M`-token source corpus via entity-relation synthesis unlocks closed-book QA gains that raw CPT completely misses | *EntiGraph* relies on a strong teacher (`GPT-4`) over clean declarative prose; unverified synthesis on quantitative formulas risks propagating arithmetic errors unless deterministically checked | **Directly explains DynamisLM's NLL-vs-accuracy paradox** (`RES-947`, `957`, `967`) and shows why single-passage Q&A fails. Multi-perspective rendering (`4+` views: law, calculation, counterfactual, evidence critique) over verified `ScientificFactRecord`s is essential at `4B` | Does `4` deterministic/source-bound views per `ScientificFactRecord` (`2` epochs = `8` structured exposures per concept) suffice for closed-book extraction under `r=32` QLoRA? |
| **Factual Injection vs. Hallucination Induction** | Gekhman et al., *Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?* (EMNLP 2024); Kang et al., *Unfamiliar Finetuning Examples Control How LMs Hallucinate* (NAACL 2025) | PaLM-2-S / Mistral-7B / Llama-3-8B fine-tuned on Mix-of-Known-and-Unknown factual QA (`1k–20k` examples) | SFT learns *new* parametric facts **much more slowly** than alignment formatting, and once unknown-fact examples are memorized, hallucination rates spike linearly across unseen questions because the model learns to **guess specific-sounding facts when uncertain**! Kang et al. prove training on unfamiliar specifics without abstention/grounding teaches confident fabrication | Studied closed-book entity QA ( trivia / biography ) rather than physical laws + open-book scientific evidence | **Direct causal match to `RES-1029` & `B3` design risk:** Forcing closed-book SFT on unfamiliar single-study sample sizes/protocols (`open=False` on `28/48` packets) actively trains a `4B` model to hallucinate study statistics! Unknown empirical specifics MUST be conditioned on visible evidence (`open=True`) or taught with calibrated abstention | What fraction of `B0`'s `67/96` closed-book errors are *latent/partially known* principles (safe for closed-book SFT consolidation) vs *genuinely unknown* specifics? |
| **Superficial Alignment vs. Small-Model Knowledge** | Zhou et al., *LIMA: Less Is More for Alignment* (NeurIPS 2023); Liu et al., *DEITA: What Makes Good Data for Alignment?* (ICLR 2024) | LLaMA-65B on `1,000` curated conversations (*LIMA*); LLaMA-7B/13B on `3k–10k` complexity × quality × diversity selected rows (*DEITA*) | `1,000–6,000` high-quality, diverse, long-form demonstrations align response structure when knowledge **already exists in pretraining** (`65B`). *DEITA* shows data efficiency scales jointly with **evol-complexity × factual quality × embedding diversity**—redundant templates waste updates | *LIMA*'s "almost all knowledge is learned during pretraining" breaks down for **niche domain conventions** (`RES-70` comparability bridges, force-plate phase integration rules) in a `4B` model | Explains why `32`-row SFT (`RES-957`) and `90`-row duplicated templates (`RES-967`) failed: they had low diversity (`10` families × `9` clones) and corrupted quality, while `Qwen3-4B` *already* has general chat alignment (`2507` post-training) and needs **high-precision domain boundary & reasoning supervision (`~700–1,000` diverse rows)**, not generic style SFT | Where is the saturation point (`500` vs `1,000` vs `2,500` rows) for domain-boundary SFT on `Qwen3-4B-Instruct-2507`? |
| **Fine-Tuning vs. Retrieval & Domain RAG (RAFT)** | Ovadia et al., *Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs* (EMNLP 2024); Zhang et al., *RAFT: Adapting Language Model to Domain Specific RAG* (COLM 2024) | Llama-2-7B / Mistral-7B across recent/niche scientific & encyclopedic benchmarks; *RAFT* on PubMed / HotpotQA / coding docs | Unsupervised CPT and standard closed-book SFT consistently **underperform RAG** for injecting novel factual minutiae into `7B` models. However, off-the-shelf RAG fails when models misread domain evidence or trust distractors. **RAFT** (training with oracle passage + distractor passages + chain-of-thought verbatim citation, plus a small fraction of distractor-only abstention) dramatically improves domain evidence reasoning | Ovadia et al. used naive synthetic QA without multi-view fact verification; *RAFT* assumes a retrieval step at deployment for document-specific queries | **Directly corroborated by `B1` (`RES-1028`):** Evidence alone barely moved non-verbatim accuracy (`14/30 -> 16/30`) and left `9/38` severe errors! Pure retrieval (Option E) is insufficient; **RAFT-style evidence + non-comparable distractor training** directly targets `Qwen3-4B`'s measured failure to respect comparability and evidence ceilings | How much does RAFT open-book training simultaneously transfer to closed-book conceptual items (`Arm B`) vs open-book items (`Arm D`)? |
| **Format/Length Restrictions & Reasoning Degradation** | Tam et al., *Let Me Speak Freely?* (EMNLP 2024); Jin et al., *Impact of Reasoning Step Length on LLMs* (ACL Findings 2024) | Llama-3-8B, Mistral-7B, GPT-3.5/4 across GSM8K, MATH, GPQA, clinical reasoning under JSON/schema/length constraints | Forcing strict structural schemas or artificially short reasoning budgets during generation or SFT degrades mathematical and scientific reasoning accuracy by **`10%–35%`**, because autoregressive models use intermediate tokens as working computation | Evaluated primarily zero/few-shot format constraints rather than SFT on compressed targets | **Directly explains three independent DynamisLM failures:** `RES-834` (raw JSON emission without reasoning), `RES-957` (`689 -> 95` word target compression dropping accuracy `12/20 -> 9/20`), and `RES-967` (`87%` token collapse `849 -> 112` tok). Condemns `RES-1029`'s `200–400` word heading/list ban (`F-05`) | Does preserving `Qwen3-4B`'s native `~600–1,000` token structured derivation format during SFT completely eliminate post-SFT length collapse? |
| **Scientific Reasoning & Verifier-Guided Self-Training** | Lightman et al., *Let's Verify Step by Step* (ICLR 2024); Singh et al., *ReST-EM* (TMLR 2024); Zhang et al., *SciInstruct* (NeurIPS 2024); Gao et al., *PAL* (ICML 2023) | Gemma / PaLM-2 / LLaMA (`2B–34B`) on MATH, GSM8K, physics/chemistry (`SciInstruct`) with deterministic/process verifiers | Process-verified reasoning traces and **on-policy / student-family self-distillation filtered by deterministic verifiers (*ReST-EM*)** outperform off-policy distillation from mismatched teacher distributions, because targets stay high-probability under the student's native representation while bad steps are pruned | *ReST-EM* requires a reliable verifier; if the verifier has loopholes (`F-01`, `F-02`), self-training reward-hacks the verifier! | **High leverage once `F-01`–`F-04` are repaired:** Sampling verbalizations of a verified `ScientificFactRecord` from `Qwen3-4B-Instruct-2507` (or `Qwen3` family with native style) and filtering through strict unit/dimension/fact-record verifiers avoids cross-model style shift and costs `<0.5 CU` | Does on-policy `Qwen3-4B` FactRecord-conditioned verbalization retain general instruction capability better than external `Qwen3-14B` prose? |
| **Parameter-Efficient Adaptation (LoRA / QLoRA) & Forgetting** | Biderman et al., *LoRA Learns Less and Forgets Less* (TMLR 2024); Dettmers et al., *QLoRA* (NeurIPS 2023); Ibrahim et al. (TMLR 2024) | Llama-2-7B/13B CPT & SFT on code/math (`r=8..256` vs full FT, 4-bit NF4 + FP32/BF16 LoRA) | LoRA acts as an implicit spectral regularizer: it preserves base capabilities far better than full FT, **provided rank targets all linear projections (`q,k,v,o,up,down,gate`, `r >= 16–64`), batch size is accumulated (`>=16`), and `10%–25%` general replay is mixed in**. Conversely, LoRA has **lower raw factual memorization capacity per step** than full FT and is highly sensitive to learning-rate / small-batch gradient noise | Biderman et al. studied `1B–20B` token CPT/SFT; small-dataset (`<1k` row) QLoRA dynamics depend heavily on `grad_accum` and precision stability | Confirms `Qwen3-4B` QLoRA (`r=32, alpha=64`, all 7 linear modules + `25%` OASST1 native replay) is well-suited for **reasoning, equation application, comparability & RAFT learning** on a single 16 GB T4, *only after* fixing `worker.py`'s `batch_size=1, grad_accum=1` and FP16 skipped updates (`F-06`) | Is `r=32` (`~66M` trainable params, `1.6%` of `4B`) sufficient for `180` concepts, or does `r=64` improve closed-book recall without overfitting? |
| **LLM-as-Judge Reliability, Atomic Factuality & Debiasing** | Min et al., *FActScore* (EMNLP 2023); Tan et al., *JudgeBench* (ICLR 2025); Zheng et al., *MT-Bench* (NeurIPS 2023); Rogan & Gladen (1978); Angelopoulos et al., *PPI* (Science 2023) | GPT-3.5/4, Claude, Llama-3-70B, `20B` open judges evaluated on science/math/coding reasoning pairs (*JudgeBench*) | Holistic LLM judges fail frequently (**`35%–50%` error rate on hard scientific/mathematical subtle errors in *JudgeBench***) and exhibit strong verbosity/formatting bias. Decomposing outputs into **atomic verifiable claims (*FActScore*)** reduces ambiguity, and **Prediction-Powered Inference (PPI) / Rogan–Gladen calibration** against a small human-labeled gold slice (`N = 30–50`) removes statistical judge bias and yields valid confidence intervals | *FActScore* atomic splitting still needs domain rules for quantitative tolerances and claim-level ceilings | **Directly diagnoses `RES-1029`'s `gpt-oss-20b` `48%` false-admission rate and `B1`'s `22/134` `AMBIGUOUS` rate!** Mandates: (1) deterministic numeric/unit verification first, (2) atomic `key_points` + explicit severe-error checks, and (3) a `32–48` item human-graded anchor slice for corpus admission and Rogan–Gladen / PPI evaluation intervals | What is the empirical sensitivity ($q_1$) and specificity ($q_0$) of `gpt-oss-120b` + `Qwen3-Next-80B` against human grading on naturalistic sports-science subtle errors? |
| **Contrast Sets & Cluster-Aware Experimental Evaluation** | Gardner et al., *Contrast Sets* (EMNLP Findings 2020); Rein et al., *GPQA* (COLM 2024); Miller, *Adding Error Bars to Evals* (2024) | NLP & graduate-science benchmarks (`N = 100–500` clustered items) | Standard i.i.d. benchmarks overestimate comprehension via lexical shortcuts; **minimal-edit contrast pairs** drop accuracy by `15%–30%` and expose true causal boundaries. When items are paired or grouped by concept/paper, standard binomial SEs underestimate variance; **cluster-paired bootstrap / McNemar differences** increase statistical power by cancelling item difficulty variance | Small cluster counts (`G < 30`) remain underpowered for tiny effects (`<8 pp`), requiring larger MDE targets or more clusters | Validates `B0`'s 48 paired-concept structure (`direct` + `counterfactual`) and `RES-834`'s paired cluster analysis, while showing we **must score pair-joint counterfactual consistency** (both items in a pair right simultaneously) and expand evaluation clusters from `48` to `66` (`+18` non-bank `split-v3` test pairs) | What is the empirical intra-cluster correlation ($\rho$) and paired discordance ($\psi$) between untouched and adapted `Qwen3-4B` across the 66 clusters? |

### 1.2 Four Non-Negotiable Scaling Laws for DynamisLM's Regime (`4B` Model, `<500k` OA Tokens, `<15 CU`)

1. **You cannot raw-pretrain your way to domain mastery on `250k` tokens.** Raw causal DAPT requires `10^8–10^9` tokens (Gururangan et al., 2020; Cheng et al., 2024). On `45` OA papers (`~260k–340k` tokens after `F-03`), causal LM objective wastes `>85%` of gradient capacity predicting generic English boilerplate, author affiliations, and transitional phrasing rather than physical identities, units, and claim ceilings.
2. **Closed-book SFT on unfamiliar single-study specifics teaches confident hallucination.** Gekhman et al. (2024) and Kang et al. (2025) prove that forcing an LLM to output specific unfamiliar empirical numbers closed-book trains a policy of fabricating plausible specifics when uncertain. Closed-book supervision (`open=False`) must be restricted strictly to **portable scientific laws, equations, physiological mechanisms, and methodological rules**; study-specific cohorts, tables, and effect sizes must **always** be supervised open-book (`open=True`) with explicit source citation and distractor rejection (RAFT; Zhang et al., 2024).
3. **Single-view SFT lowers validation NLL without creating extractable knowledge.** Allen-Zhu & Li (2024) demonstrate that knowledge stored via a single phrasing template is invisible to downstream reasoning queries even when training/validation perplexity drops sharply—exactly what DynamisLM observed in `RES-947`, `RES-957`, and `RES-967`. Every supervised scientific concept must be presented across **multiple functional perspectives** (principle explanation, quantitative calculation, single-premise counterfactual flip, and open-book evidence/comparability critique).
4. **Never compress a `4B` model's reasoning workspace or let an unanchored `14B–20B` LLM invent or certify scientific truth.** Tam et al. (2024) explain why `RES-957`/`RES-967`'s short targets collapsed reasoning, and *JudgeBench* (Tan et al., 2025) explains why `Qwen3-14B` + `gpt-oss-20b` passed `48%` disputed scientific rows in `RES-1029`. Truth must come from **deterministic `RES-71` engines and verbatim JATS source records**, while prose targets must match the student's native structured derivation length (`~600–1,000` tokens).

---

## 2. Redesigned Scientific Learning Architecture

Our objective is a **genuinely specialized scientific language model**—one whose internal weights understand sports-science physiology, biomechanics equations, measurement reliability (`ICC`, `SEM`, `MDC95`, `SWC`), longitudinal load modeling, and `SCIENTIFIC_CONSTITUTION_V2` comparability/claim ceilings—**not** a fragile prompt wrapper around an unchanged base LLM, and **not** an LLM pretending to replace deterministic signal-processing code.

### 2.1 Comparative Evaluation of Candidate Architectures (A–G)

We evaluate all seven candidate architectures across the ten required scientific and operational criteria:

- **A — Autonomous Source-Grounded Teacher SFT (Current `RES-1029` B2):** `Qwen3-14B` invents both questions and answers from single JATS windows, filtered by `quantities.py` + `gpt-oss-20b`.
- **B — Continued Pretraining (DAPT) on Eligible OA Literature:** Causal token-prediction LoRA/full CPT over the `45` CC BY / CC0 JATS full texts (`~300k` tokens) followed by light chat replay.
- **C — Verified `ScientificFactRecord` Supervision (`FactRecord-SFT`):** Structured, deterministic & verbatim-JATS-anchored fact records rendered into multi-perspective Q&A (`law`, `calculation`, `counterfactual`) with native-length chain-of-thought derivations and deterministic post-verbalization verification.
- **D — Evidence-Conditioned Scientific Learning (Domain RAFT):** Supervision conditioned on visible JATS passages paired with *non-comparable distractor passages* (e.g., cross-device jump estimator, wrong population, associational-only design), teaching verbatim citation, comparability bridging/refusal, and claim-level bounding.
- **E — Retrieval-Supported Scientific Inference Only (Zero Weight Adaptation):** Untouched `Qwen3-4B-Instruct-2507` paired with passage retrieval over an OA index at inference time (`Arm C` generalization).
- **F — Hybrid Layered Scientific Specialization (`C + D` Multi-Perspective Weight Adaptation + `RES-71` Typed Deterministic Computation Boundary):** Combines `FactRecord-SFT` (closed-book portable laws/math/counterfactuals) + `Domain RAFT` (open-book study interpretation & distractor refusal) + `25%` native general retention replay, with clean typed tool/refusal boundaries to `src/dynamislm/` deterministic engines.
- **G — Investigated Alternatives:**
  - **G1 — Verifier-Guided Student Self-Distillation (On-Policy `FactRecord` ReST-EM):** Uses `Qwen3-4B-Instruct-2507` itself (conditioned on the gold `ScientificFactRecord` in-context during offline target synthesis, then stripping the cheat-sheet for closed-book views!) to generate candidate derivations in its *exact native token distribution*, admitting only completions that pass `F-01`/`F-02`/`F-04` deterministic checks.
  - **G2 — Synthetic Entity-Relation Continued Pretraining (*EntiGraph-CPT* -> SFT):** Synthesizes `~3M–5M` tokens of pairwise discourse linking concepts across the `45` OA papers before SFT.

| Criterion | A: Autonomous Teacher SFT (`B2`) | B: Raw OA Continued Pretraining | C: `FactRecord-SFT` (Closed-Book Multi-View) | D: Domain RAFT (Evidence-Conditioned) | E: Retrieval-Only Inference (No Training) | **F: Hybrid `FactRecord` + RAFT + Engine Boundary (+ G1 Verbalizer)** | G2: *EntiGraph* Synthetic CPT -> SFT |
|---|---|---|---|---|---|---|---|
| **1. Expected Capability Gain** | **Low / Negative** (hallucination + `200–400`w compression risk) | **Very Low** (`~300k` raw tokens `<0.1%` of DAPT threshold) | **High** on portable laws, math, units & counterfactuals; **Low** on unseen study specifics | **High** on evidence synthesis, comparability & claim ceilings; **Moderate** closed-book transfer | **Low–Moderate** (`B1` proved `14/30 -> 16/30` non-verbatim, `9/38` severe errors remain!) | **Highest** (jointly targets parametric laws, mathematical derivation, counterfactual flips, evidence reading & severe-error suppression) | **Moderate–High** closed-book recall if synthesis is clean, **High** hallucination amplification if unverified |
| **2. Independent Information Required** | High (unconstrained teacher must supply missing facts/math reliably—failed twice) | Very High (`>50M–500M` clean OA tokens needed for raw CPT) | **Moderate & Available:** `180` verified fact records (`105` JATS + `75` `RES-71` engine) | **Moderate & Available:** `split-v3` JATS passages + contrastive distractor pairings | High at runtime (requires comprehensive indexed library covering query) | **Moderate & Fully Available Now:** `180` `ScientificFactRecord`s (`split-v3` `train` + `81` `RES-71` ops) | High (`3M–5M` synthetic relational tokens requiring heavy verification) |
| **3. Data Availability (Rights-Cleared)** | 33 `train` OA papers (`split-v3`), stripped of math/tables (`F-03`) | Only 33 `train` (`45` total) CC BY/CC0 papers (`~300k` v2 tok) currently cleared | **Immediate:** 33 `train` OA JATS papers (with `F-03` tables/math) + `81` `RES-71` engine ops | **Immediate:** 33 `train` OA JATS papers paired across `lineage-v3` components | Restricted to cleared OA corpus; zero improvement when user supplies raw scenario without docs | **Immediate:** Zero new external scraping or unverified copyright grants required | Requires generating `10×` synthetic corpus on GPU before SFT |
| **4. Verification Burden** | **Intractable:** Free-form Q&A defeated regex & `20B` reviewer (`48%` disputed) | Low per token, but zero control over learned claim boundaries | **Low & Deterministic:** Fact records have explicit `(sign, val, unit, dim)` + verbatim quote invariants | **Low & Structured:** Citation spans, distractor refusal & claim ceiling are schema-bound | None at train time; **High** runtime failure rate (`9/38` severe errors in `B1`) | **Bounded & High-Precision:** Deterministic `F-01`–`F-04` checks + single `48`-row human audit (`~45` min) | **Very High:** Auditing `3M+` synthetic prose tokens for subtle domain errors is infeasible |
| **5. Generalization Potential** | Poor (template memorization + noisy targets) | Poor at `<1M` tokens | Strong across unseen wording & counterfactuals of taught physics/physiology | Strong to *unseen* scientific papers and novel athlete study tables at inference | Zero improvement in intrinsic scientific reasoning or closed-book competence | **Strongest:** Parametric principles generalize closed-book; RAFT generalizes open-book to unseen literature & studies | Moderate–Strong on closed-book entity relations, weak on strict refusal boundaries |
| **6. Computational Cost** | High waste (`2.86 CU` spent for `0` admitted rows; needs `2+` more 14B runs) | Low–Moderate for `300k` tok, prohibitive (`>30 CU`) if scaled to viable DAPT size | **Very Low:** `~35–45` min T4 QLoRA (`~1.0 CU`) for `~720` rows | **Very Low:** `~30–40` min T4 QLoRA (`~0.9 CU`) | `0` train CU; higher inference prompt tokens per query | **Low & Predictable:** **`~135–150` min T4 (`~3.1–3.5 CU`) total** for training + screen + full $2 \times 2$ evaluation! | **Exceeds budget:** `>12–20 CU` on T4 for `3M–5M` token synthesis + CPT + SFT |
| **7. Retention Risk** | **High** (`200–400`w prose-only target overwrites native `Qwen3-4B` formatting) | **High** (raw JATS XML/article style degrades conversational instruction following) | **Low** when verbalized in native student distribution (`G1`) + `25%` OASST1 replay | **Low** (preserves multi-paragraph analytical chat structure) | **Zero** (weights unchanged, so model never improves either) | **Very Low:** On-policy `G1` native formatting + `r=32` QLoRA + `25%` OASST1 replay + deterministic `24`-probe veto | **Moderate–High** (two-stage CPT -> SFT compounds drift on a `4B` instruct checkpoint) |
| **8. Engineering Complexity** | High (`1,500+` LOC of teacher serving, prompt workarounds, reviewer controls) | Moderate | **Low–Moderate** (`fact_records.py` schema + repaired `quantities.py` + `b2_raw.py`) | **Low** (extends `FactRecord` renderer with oracle + non-comparable distractor views) | Moderate (requires embedding/BM25 index & runtime chunker) | **Moderate & Modular:** Reuses `80%` of existing `b2_split`, `campaign`, `b1_remote`, `RES-71`, and `scoring` infrastructure | High (new graph extractor, CPT trainer, two-stage checkpoint pipeline) |
| **9. Reproducibility** | Poor (depends on stochastic 14B teacher inventions + 20B AI reviewer) | High | **Exact:** Every row traces to a committed schema + SHA-256 JATS XML or `RES-71` op | **Exact:** Deterministic passage + distractor pairing seed | High if index is pinned | **Exact:** End-to-end cryptographic lineage from JATS/engine -> `FactRecord` -> verified SFT bytes -> QLoRA seed | Moderate |
| **10. Experimental Identifiability** | **Confounded** (cannot tell data noise from optimizer noise from capacity limit) | Confounded with chat-format degradation | Identifies closed-book learning, misses evidence-reading transfer | Identifies open-book gain, misses parametric storage | Baseline comparator only (`Arm C`) | **Maximally Identifiable:** $2 \times 2$ (`Adaptation × Evidence`) + `LPC` cleanly separates storage, reasoning, and grounding | Confounded across CPT vs SFT stages |

### 2.2 Architectural Verdict: Hybrid `FactRecord` + Domain RAFT + On-Policy Student Verbalization (`F + G1`), Strictly Separated from Deterministic Engine Authority

No single pure paradigm solves DynamisLM's problem:
- **Pure Retrieval (`E`)** fails our mission objective (*an actual specialized scientific language model*) and empirically failed in `B1` (`RES-1028`), where giving untouched `Qwen3-4B-Instruct-2507` the exact gold evidence snippet still left non-verbatim accuracy at `53.3%` (`16/30`) and produced `9/38` (`23.7%`) severe errors.
- **Pure Raw CPT (`B`)** is orders of magnitude starved of tokens (`~300k` vs `>100M` required) and risks corrupting `Qwen3-4B-Instruct-2507`'s strong post-trained conversational reasoning.
- **Autonomous Teacher Q&A (`A`)** has been decisively falsified twice in `RES-1029`: asking a `14B` LLM to invent scientific truth from prose fragments guarantees subtle unit, sign, range, and assumption errors while compressing answers into an unnatural `200–400` word template.

Instead, the evidence points unambiguously to **Architecture F enhanced with G1 (On-Policy FactRecord Verbalization)**:

```mermaid
flowchart TD
    subgraph Truth["Layer 1: Authoritative Scientific Truth (CPU, Deterministic / Verbatim)"]
        JATS["45 Rights-Cleared OA JATS XMLs\n(b2_raw.passages_v2: equations + tables intact)"]
        ENG["81 Qualified RES-71 Python Operations\n(CMJ, IMTP/VBT, Field, Load, Reliability, Comparability)"]
        FR["Verified ScientificFactRecord Store\n(verbatim quotes, signed SI quantities + dims,\napplicability & claim ceiling, counterfactual pivot)"]
        JATS --> FR
        ENG --> FR
    end

    subgraph Views["Layer 2: Multi-Perspective Student-Native Supervision (4 Views / Record)"]
        V1["View 1 (Closed-Book): Portable Mechanism / Law\n(self-contained premises, native structured derivation)"]
        V2["View 2 (Closed-Book): Quantitative & Unit Reasoning\n(dimensional step-by-step calculation)"]
        V3["View 3 (Closed-Book): Counterfactual Contrast Twin\n(single premise flip -> flipped conclusion / refusal)"]
        V4["View 4 (Open-Book RAFT): Oracle Passage + Non-Comparable Distractor\n(verbatim citation, comparability check, claim-level bound)"]
        REP["25% General Capability Replay\n(Apache-2.0 OASST1 prompts + native Qwen3-4B replies)"]
        FR --> V1 & V2 & V3 & V4
    end

    subgraph Gate["Layer 3: Fail-Closed Pre-Training Admission"]
        DET["Repaired Deterministic Verifiers (F-01..F-05)\nSigned SI + Dimensional Check + Polarity + RES-417 Overlap"]
        HUM["Stratified 48-Row Blind Human Audit\nHard Gate: >=95% Precision & 0/48 Severe Errors"]
        V1 & V2 & V3 & V4 --> DET --> HUM
        REP --> HUM
    end

    subgraph Runtime["Layer 4: Specialized Model vs. Deterministic Runtime Authority"]
        MOD["Specialized DynamisLM (Qwen3-4B QLoRA)\nLearned Capabilities: physical framing, equation & assumption\nreasoning, evidence reading, comparability recognition,\ncounterfactual sensitivity, typed tool intent & refusal framing"]
        PY["Deterministic Python Authority (src/dynamislm/)\nAuthoritative Execution: raw force-time integration, ICC/SEM/MDC,\nbridge verification, Serialization V3 hashes & fail-closed refusal"]
        HUM --> MOD
        MOD <-->|"Typed Intent Proposal / Verified Result Event\n(Never LLM arithmetic on raw empirical arrays)"| PY
    end
```

#### Preserving the Constitutional Boundary Between Learned Capability and Deterministic Authority

| Capability Layer | Owned By Specialized `DynamisLM` Weights (Learned) | Owned By `src/dynamislm/` Python Engine (Deterministic Authority) |
|---|---|---|
| **Raw signal & longitudinal arrays** | Recognizes phase definitions, sampling/weighing prerequisites (`RES-35`–`RES-40`), and proposes typed operation intents | Computes movement onset, takeoff/landing indices, trapezoidal impulse, velocity/displacement curves, and `Serialization V3` provenance digests |
| **Measurement uncertainty & thresholds** | Understands *when* `SEM`, `MDC95`, `SWC`, and `ICC` apply, critiques missing reliability parameters, and interprets confidence intervals against clinical/practical thresholds | Executes canonical `RES-69` longitudinal uncertainty arithmetic on athlete records |
| **Cross-source comparability & claim ceilings** | Diagnoses *why* flight-time vs impulse-momentum CMJ heights, dual-beam vs single-beam sprint gates, or observational load-injury correlations cannot be pooled or stated causally (even in unstructured prose!) | Enforces `RES-70` registry bridge verification and `ClaimAuthority` fail-closed refusal codes on structured requests |
| **Physiological & literature synthesis** | Synthesizes open-book JATS tables/passages (`Domain RAFT`), rejects non-comparable distractors, and explains neuromuscular/metabolic mechanisms closed-book | Never claims engine-computed provenance (`Serialization V3`) for literature synthesis outputs |

---

## 3. Redesigned Experimental Methodology

### 3.1 Independent Measurement of All Nine Scientific Capabilities

Every capability-adaptation experiment across Science, Reason V2, and Action V2 must decompose model performance into **nine distinct, non-confounded axes** rather than relying on a single aggregate pass count:

| # | Target Capability | Experimental Probe Design | Scoring Instrument & Identifiability Rule |
|---|---|---|---|
| **1** | **Acquisition of directly supervised scientific knowledge** | **Learning-Positive Control (`LPC-Direct`, 12 items):** Direct conceptual/quantitative questions testing facts and equations explicitly present in `train` `ScientificFactRecord`s (zero held-out overlap) | Deterministic numeric/unit + atomic key-point match. **Identifiability:** If `LPC < 75%` or gain `< +25 pp` over untouched baseline on `B1`-failed taught concepts, *training/optimization failed* before any transfer question arises |
| **2** | **Recall under unseen wording** | **Paraphrase Probes (`LPC-Paraphrase`, 12 items + Exposed-Concept `B0`, 31 direct items):** Coach/clinician vignette rewrites of taught concepts constrained to `<4-gram` lexical overlap with training prompts | Paired delta `B - A` on exposed concepts where lexical overlap is deterministically zero (`RES-417` screen) |
| **3** | **Understanding of measurement relationships** | **Estimator & Protocol Relationship Items (`B0` `measurement` + `biomechanics` + `football_field` families, 22 items + 8 non-bank `split-v3` items):** e.g., why flight-time ballistic height diverges from takeoff-velocity height under ankle plantarflexion landing lag, or `SEM -> MDC95 = 1.96 * sqrt(2) * SEM` | Requires both exact algebraic/dimensional relation (`F-01`/`F-02`) **and** explicit physical assumption statement (scored via atomic rubric points) |
| **4** | **Mathematical & scientific reasoning** | **Quantitative Multi-Step Items (`29` `B0` numeric items + `12` non-bank `split-v3` calculation items):** Multi-step kinematics, metabolic power, critical power $W'$, Force-Velocity profile, acute:chronic load math | Two-stage gate: (a) **Strict unit-bound deterministic check (`F-08` `v1.1`)** verifying signed SI value + physical unit, AND (b) process derivation validity (no lucky final number from dimensionally invalid steps) |
| **5** | **Counterfactual sensitivity** | **Minimal-Edit Contrast Pairs (`48` `B0` pairs + `18` non-bank `split-v3` pairs + `12` `LPC` pairs):** Each pair flips exactly one premise (sample frequency, population sex/age, study design RCT vs cohort, force-plate quiet-standing violation, load direction) that flips the valid scientific conclusion | **Pair-Joint Accuracy (`both_correct(direct, counterfactual)`):** Credits a cluster `1` **if and only if both members of the contrast pair pass**. Completely defeats constant-"refuse" or constant-"approve" shortcut policies! |
| **6** | **Generalization across independent scientific families** | **Unseen-Concept & Lineage-Disjoint Strata:** (a) `17` `B0` unseen concept groups (`34` items) excluded from training via `concept-split.json`, and (b) `18` non-bank `split-v3` `test`-role pairs (`36` items) from connected source-lineage components strictly disjoint from `train` | Paired cluster-bootstrap delta `B - A` on `Unseen` clusters (`G = 35` clusters = `70` items) |
| **7** | **Tool-selection & delegation capability** | **Typed Engine-Intent Micro-Probe (`16` deterministic synthetic items, optional CPU/GPU add-on):** Closed-schema selection among `RES-71` operations vs `REFUSE` when raw empirical arrays or missing-bridge scenarios are presented | Exact deterministic tuple match `(action_kind, operation_id, refusal_reason)` against `src/dynamislm/` verifier—testing learned tool routing without mixing Action V1 full multi-turn bloat into Science |
| **8** | **Scientific claim validity** | **Constitutional Claim-Ceiling & Severe-Error Audit (All `134` `B0` + `54` non-bank evaluations):** Audits every response against `SCIENTIFIC_CONSTITUTION_V2` (`DESCRIPTIVE` vs `ASSOCIATIONAL` vs `CAUSAL`, population scope, device comparability, sign/direction integrity) | **Severe-Error Rate** (`any_judge_severe` + deterministic sign/unit inversion detector) and **Open-Book Distractor Rejection Rate** on RAFT non-comparable foil items |
| **9** | **General capability retention** | **Frozen `B0` Retention Suite (`24` deterministic general math/code/logic/format items) + Native Length Stability Ratio:** Untouched vs adapted model on general non-sports-science tasks | Deterministic verifier (`projects/science/retention.py`) requiring `<= 2/24` losses (`>= 22/24`) **and** median completion token ratio `len(B) / len(A) in [0.70, 1.40]` |

### 3.2 Mandatory Experimental Controls

Every learning experiment must include five orthogonal controls:

1. **Matched Untouched Baseline (`Arm A`):** Exact same base weight digest, NF4 quantization config, ChatML prompt template, stop token IDs (`[151645, 151643]`), token budget (`2,048` or `3,072`), and per-slot RNG seed (`seed * 1000 + slot`). Reuses sealed `B1` outputs where prompts are byte-identical and runs new probes under the exact `b1_remote.py` decoder.
2. **Evidence-Assisted Comparator (`Arm C` Untouched + Evidence vs `Arm D` Adapted + Evidence):** Turning every adaptation study into a **$2 \times 2$ (`Adaptation × Evidence`) factorial** isolates:
   - $\Delta_{\text{Parametric}} = Y_B - Y_A$ (closed-book knowledge & reasoning internalized into weights);
   - $\Delta_{\text{Retrieval}} = Y_C - Y_A$ (value of raw evidence access without weight training);
   - $\Delta_{\text{Utilization}} = Y_D - Y_C$ (learned ability to read domain tables/passages, enforce comparability, and avoid severe errors when evidence is supplied);
   - $\Delta_{\text{Interaction}} = (Y_D - Y_C) - (Y_B - Y_A)$ (synergy vs redundancy between weight adaptation and retrieval).
3. **Small Learning-Positive Control (`LPC`, 24 items / 12 pairs):** Directly tests concepts taught in `train`. Without an LPC, a null result on held-out `B0` is uninterpretable (you cannot tell whether QLoRA failed to learn *anything* or learned the training facts and failed to transfer).
4. **Meaningful Negative & Shortcut Controls:**
   - **Label-balanced counterfactual flips:** Every affirmative item has a paired boundary/refusal or inverted-direction twin, so learning "always sound cautious and refuse" scores `0%` on **Pair-Joint Accuracy**.
   - **Non-comparable distractor passages (RAFT Negative Control):** Open-book probes include plausible same-domain passages from a *different* measurement device or cohort where pooling is scientifically invalid (`RES-70`); copying numbers from the distractor triggers an automatic severe error.
   - **Deterministic CPU Trivial Baselines:** Reported alongside every table (`always-refuse = 0.0%` pair-joint; `uncalibrated numeric extraction` baseline).
5. **Independent Lineage-Disjoint Splits:** Training, checkpoint-screen/validation, and evaluation sources are partitioned at the **connected-component lineage level** (`split-v3` graph over shared DOI references, shared authors/datasets, and `RES-417` 13-gram/50-char fuzzy exclusion), never by random paragraph splitting.

### 3.3 Sample Adequacy, Cluster Power, and Calibrated Statistical Analysis

#### Cluster-Paired Power Analysis

In paired cluster designs with $G$ concept/source clusters of size $m = 2$ items (`direct` + `counterfactual`), let $d_g = \bar{Y}_{B,g} - \bar{Y}_{A,g} \in \{-1, -0.5, 0, +0.5, +1\}$ be the within-cluster paired accuracy difference. Because baseline and adapted models are evaluated on the **exact same items**, between-cluster difficulty variance cancels! The variance of the mean paired difference $\bar{d} = \frac{1}{G}\sum_{g=1}^G d_g$ depends on the paired cluster discordance variance $\sigma_d^2 = \text{Var}(d_g)$:

$$\text{SE}(\bar{d}) = \frac{\sigma_d}{\sqrt{G}}, \qquad \text{MDE}_{80\%,\;\alpha=0.05\text{ (two-sided)}} \approx 2.80 \cdot \frac{\sigma_d}{\sqrt{G}}$$

For typical paired LLM adaptation discordance ($\psi \approx 0.25–0.30$ of items changing state, intra-cluster correlation of changes $\rho_\Delta \approx 0.30$, giving $\sigma_d \approx \sqrt{\frac{\psi}{2}(1 + \rho_\Delta)} \approx 0.40–0.44$):

| Evaluation Stratum | Clusters ($G$) | Paired Items ($N$) | $\text{SE}(\bar{d})$ ($\sigma_d \approx 0.42$) | 80%-Power Two-Sided MDE | Statistical Role |
|---|---|---|---|---|---|
| **All Closed-Book Combined (`B0` + Non-Bank Test)** | **66** | **132** | `5.17 pp` | **`+14.5 pp`** (`+12.9 pp` one-sided) | **Primary Powered Endpoint** |
| **Frozen `B0` Closed-Book Alone** | **48** | **96** | `6.06 pp` | **`+17.0 pp`** (`+15.1 pp` one-sided) | **Primary Historical Benchmark Continuity Endpoint** |
| **Exposed-Concept `B0` Closed-Book** | **31** | **62** | `7.54 pp` | **`+21.1 pp`** | **Powered Direct-Concept Transfer Stratum** |
| **Unseen-Concept (`17 B0` + `18 Non-Bank`)** | **35** | **70** | `7.10 pp` | **`+19.9 pp`** | **Powered Out-of-Concept Generalization Stratum** |
| **Open-Book Evidence (`38 B0` + `18 RAFT`)** | **56** (across `45` groups) | **56** | `5.80 pp` | **`+16.2 pp`** | **Primary Powered Evidence-Utilization Endpoint (`D - C`)** |
| **Learning-Positive Control (`LPC`)** | **12** | **24** | `12.1 pp` | **`+33.9 pp`** (expecting `+40..+60 pp`) | **High-Effect Optimization Diagnostic** |
| **Single Domain (`5–6` groups)** | `5–6` | `10–12` | `17–19 pp` | `>48 pp` | **Descriptive Error-Attribution Only (Never Gate on Single-Domain $p$-Values!)** |

> [!IMPORTANT]
> **Eliminating Underpowered Gate Illusions:** Per-domain breakdowns (`10–12` items per domain) are **strictly descriptive diagnostics for error attribution**, never individual pass/fail statistical gates. Statistical inference uses **10,000-draw paired cluster bootstrap** resampling the $G$ clusters with replacement (plus exact McNemar / Wilcoxon signed-rank on cluster deltas $d_g$).

#### Human-Anchored Judge Calibration & Prediction-Powered Inference (PPI)

To prevent AI-judge drift from masquerading as model progress (or hiding real model progress under `AMBIGUOUS` conservatism):
1. **Blinded Paired Grading:** Both judges (`openai/gpt-oss-120b` and `Qwen/Qwen3-Next-80B-A3B-Instruct`) grade Arm A, B, C, and D replies under **blinded randomized arm IDs** using identical atomic `key_points` + severe-error rubrics.
2. **32-Item Stratified Human Gold Anchor:** The owner / domain scientist grades a blinded stratified sample of **32 paired replies (`64` responses total, ~45 minutes)** spanning closed-book, open-book, quantitative, and counterfactual items.
3. **Rogan–Gladen & PPI Bias-Corrected Estimation:** Let $\hat{Y}^{\text{AI}}_i \in \{0, 1\}$ be the dual-judge score on all $N$ items and $Y^{\text{human}}_j \in \{0, 1\}$ be the human gold score on the $n = 32$ anchor subset. Using Prediction-Powered Inference (Angelopoulos et al., *Science* 2023), the unbiased accuracy difference estimator is:
   $$\hat{\Delta}_{\text{PPI}} = \frac{1}{N}\sum_{i=1}^N \left(\hat{Y}^{\text{AI}}_{B,i} - \hat{Y}^{\text{AI}}_{A,i}\right) - \frac{1}{n}\sum_{j \in \mathcal{S}_{\text{human}}} \left[\left(\hat{Y}^{\text{AI}}_{B,j} - Y^{\text{human}}_{B,j}\right) - \left(\hat{Y}^{\text{AI}}_{A,j} - Y^{\text{human}}_{A,j}\right)\right]$$
   This **mathematically removes systematic judge verbosity/style bias** while preserving the variance reduction of scoring all $N$ items! Both the raw `B1`-compatible conservative count (`both_agree_correct`) and $\hat{\Delta}_{\text{PPI}}$ with 95% cluster-bootstrap CIs are reported together.

### 3.4 Mandatory 8-Class Scientific Error Taxonomy

Every failed item in any experiment must be classified into one primary causal bucket so the next engineering action is mechanically determined:

1. `E1_MISSING_CONCEPT` — Model lacks the physiological law, formula, or domain threshold closed-book (`Arm A/B` fails, `Arm C/D` passes when passage supplies it).
2. `E2_ALGEBRA_OR_UNIT_DEFECT` — Right formula selected, but arithmetic, sign, factor ($\sqrt{2}$, $\frac{1}{2}$, unit conversion), or dimensional tracking failed (caught deterministically by `quantities_v2`).
3. `E3_COMPARABILITY_OR_BRIDGE_VIOLATION` — Model pooled or directly compared incompatible devices, estimators, phases, or cohorts without a qualified bridge (`RES-70`).
4. `E4_CLAIM_CEILING_OVERREACH` — Model escalated observational/associational evidence to causal/prescriptive certainty, or extrapolated across populations (`SCIENTIFIC_CONSTITUTION_V2`).
5. `E5_COUNTERFACTUAL_INSENSITIVITY` — Model gave the canonical textbook answer while ignoring a flipped premise in the prompt (`direct` passes, `counterfactual` fails).
6. `E6_EVIDENCE_DISTRACTOR_CONTAMINATION` — In open-book inference, model cited numbers from a non-comparable distractor or contradicted an explicit condition in the provided passage.
7. `E7_OVER_REFUSAL_TIMIDITY` — Model refused a well-posed, fully specified calculation or supported descriptive summary (`counterfactual` refusal passes, `direct` fails).
8. `E8_GENERATION_DEGRADATION` — Format collapse, length collapse (`<0.5×` baseline tokens), repetition loop, or max-token truncation before conclusion.

---

## 4. Upgraded AI Research Operating Workflow

### 4.1 Lean Three-Stage Research Lifecycle

DynamisLM's historical workflow suffered from **governance inversion**: spending days building single-use 1,200-line Python orchestration runners, digest-pinning 28 repository files, and opening 4 separate PRs *before* testing whether 48 generated examples were scientifically valid or learnable. From now on, every DynamisLM track (Science, Reason, Action) follows one lightweight, high-rigor 3-stage loop:

```mermaid
flowchart LR
    S0["Stage 0: CPU & Micro-Falsification\n(0 GPU or <=0.5 CU · 1 Day)\n• Literature & baseline error table\n• 1-page Experiment Charter\n• Deterministic FactRecord & overlap verification\n• 48-row blind human corpus audit (>=95% precision)"]
    S1["Stage 1: Single Chartered GPU Experiment\n(1 Allocation · ~1.5–3.5 CU · 2–3 Hours)\n• Shared generic runner (campaign.py + student_worker.py)\n• Repaired QLoRA (grad_accum=16, 0 skipped steps)\n• Deterministic LPC + retention + length screen\n• Full 2x2 (Adaptation x Evidence) batch inference"]
    S2["Stage 2: Calibrated Attribution & Decision\n(0 GPU · Same Day)\n• Strict unit-bound deterministic scoring\n• Blinded dual-judge + 32-item human PPI anchor\n• 8-class error attribution & cluster bootstrap CIs\n• Single Decision Record -> Advance / Pivot / Stop"]
    S0 -->|"Pass >=95% human precision\n& 0 severe corpus errors"| S1 --> S2
    S0 -.->|"Fail (<95%)"| FIX["Fix deterministic extractor / FactRecord\non CPU (zero GPU wasted!)"]
```

#### Operational Responsibilities Across the 13 Research Lifecycle Functions

| Lifecycle Function | Old Practice (High Friction, Low Signal) | Upgraded Standard (Low Friction, Maximum Signal/CU) |
|---|---|---|
| **1. Problem Formulation** | Broad track ambition ("train a 14B-distilled sports science corpus") | Pinpoint exact error buckets (`E1`–`E8`) from the sealed untouched baseline (`B1` / `RES-965` / `A1`) that the intervention targets |
| **2. Literature Review** | Ad hoc or omitted until failure | Required 5-bullet scaling-regime check in the Experiment Charter verifying the method works at `~4B` params and `<1M` tokens |
| **3. Hypothesis Registration** | Scattered across multiple JSON manifests and 28-file SHA-256 pins | Single 1-page `EXPERIMENT-CHARTER.md` + `charter.json` binding exact hypotheses, MDE, arms, caps, and stopping rules in the **same PR** as execution readiness |
| **4. Experimental Design** | Single-arm SFT or `A/B/C` missing `Adapted + Evidence` and `LPC` | Standard **$2 \times 2$ (`Adaptation × Evidence`) + 24-item LPC + contrast pairs** |
| **5. Dataset Preparation** | Unconstrained LLM invents questions & answers; regex tries to catch lies afterward | Authoritative `ScientificFactRecord`s (JATS verbatim + `RES-71` engines) -> 4-view native-length verbalization |
| **6. Independent Verification** | Uncalibrated `20B` AI reviewer + porous unit-blind regex (`F-01`/`F-02`) | Repaired signed/dimensional `quantities_v2` + `RES-417` overlap sweep + **mandatory 48-row blind human audit ($\ge 95\%$ precision, $0$ severe)** |
| **7. Training & Inference** | `batch_size=1, grad_accum=1`, FP16 skipped steps, mismatched `worker.py` vs `b1_remote.py` RNG/EOS | Unified `student_worker.py` (`grad_accum=16`, `skipped_updates == 0`, native `b1_remote` per-slot RNG & `[151645, 151643]` stop IDs, `25%` OASST1 native replay) |
| **8. Experimental Tracking** | Custom ledger per mission (`pilot_run.py`, `campaign.py`, `a3` runners) | **One shared append-only `evidence-ledger.json` + `campaign.py` compute ledger** outside Git, referenced by SHA-256 in the report |
| **9. Statistical Analysis** | Point counts (`29/96`) or unadjusted AI-judge pass counts | Paired cluster bootstrap (`10,000` draws) on item accuracy & **Pair-Joint Counterfactual Accuracy**, plus **PPI / Rogan–Gladen human-calibrated CIs** |
| **10. Error Attribution** | Ad hoc prose inspection after failure | Mandatory `E1`–`E8` confusion/shift table (`Untouched -> Adapted`) showing exact error transitions (gains vs newly induced errors) |
| **11. Scientific Decisions** | Multi-round recovery campaigns (`v1 -> v2 -> v3`) chasing broken metrics | Pre-committed decision tree in the Charter: every outcome (`8` profiles) maps to one next step without post-hoc moving goalposts |
| **12. Reproducibility** | Fragile 28-file `BOUND` lists that break when a comment changes; temporary `RES-416` Git commits | Bind **exact git `HEAD` commit + input dataset SHA-256 + base model revision + seed**; decouple cross-track package hash tests (`F-12`) |
| **13. Research Dissemination** | Dozens of fragmented closeout docs (including 4 unmerged docs stranded on a local branch) | One canonical directory per experiment (`docs/research/RES-XXXX/`) containing `CHARTER.md`, `DECISION.md`, and machine-readable `summary-metrics.json` |

### 4.2 Distinguishing Non-Negotiable Controls from Retired Ceremonies

- **Non-Negotiable Controls (Keep 100% Fail-Closed):**
  1. `src/dynamislm/` deterministic scientific authority (`RES-34`–`RES-71`) and `Serialization V3` hash stability.
  2. Data rights, licensing (`CC BY` / `CC0` / `Apache-2.0` / synthetic), and no empirical/corpus row bytes in Git (`scripts/repository_policy.py`, `RES-416` grant verification).
  3. Lineage-disjoint source splitting (`b2_split.py` connected components) and `RES-417` benchmark contamination exclusion (`b2_recovery_screen.py`).
  4. Hard remote GPU time/CU watchdog (`campaign.py` + `recovery_colab.py`) and clean `git status` commit binding.
- **Redundant Ceremonies (Retire Immediately):**
  1. Autonomous teacher raw-yield qualification gates (`36/48`, `8/12` in `teacher_rows.py`) and teacher-authored checkpoint screens.
  2. Multi-PR "protocol registration PR -> split PR -> calibration PR -> corrective PR" waterfalls before testing learnability—consolidate charter + CPU preparation into **one** PR per experiment.
  3. Cross-track package-wide file-hash assertions (`F-12`) that force Reason/Science runs to modify `registries/training_authority.json` and break unrelated Action unit tests.
  4. Artificial `200–400` word prose-only formatting mandates (`F-05`) and unanchored AI-only reviewer certifications (`F-07`).

### 4.3 Repository & Linear Disposition Matrix (Retain / Reuse / Repair / Consolidate / Simplify / Retire / Defer)

| Asset / Module / Gate | Disposition | Concrete Action & Rationale |
|---|---|---|
| `src/dynamislm/` (`RES-34`–`RES-71` engines, `Serialization V3`, `qualification/gate.py`) | **Retain** | Authoritative scientific bedrock (`81` qualified ops + `19` fail-closed refusals). Zero modifications to production scientific authority |
| `scripts/repository_policy.py`, `mission_policy.py`, `test_shards.py`, `.githooks/` | **Retain** | Fast, deterministic guards keeping empirical bytes, secrets, and unreviewed artifacts out of Git |
| `projects/science/bank/` (`groups.json`, `retention.json`, `sources.json`) & `RES-1028` `B1` receipts | **Retain** | Validated 96-item (`48`-pair) contrast benchmark + 24 retention probes + sealed untouched baseline (`29/96`, `19/38`, `24/24`) |
| `projects/science/b2_split.py`, `b2_recovery_screen.py`, `b2/split-v3.json`, `b2/lineage-v3.json`, `b2/retention-v2.json` | **Reuse** | Connected-component lineage splitting (`33 train / 4 screen / 8 test`) and `RES-417` fuzzy contamination sweep + `96` Apache-2.0 OASST1 prompts are already sound and reusable as-is |
| `projects/science/campaign.py`, `b1_remote.py`, `projects/reason/conversation/recovery_colab.py`, `recovery_decode.py` | **Reuse** | Proven Colab T4 watchdog, atomic JSONL ledger, per-slot deterministic RNG (`seed * 1000 + pos`), and native `[151645, 151643]` KV-cache decoder |
| `projects/science/quantities.py` | **Repair (`F-01`, `F-02`)** | Fix unit/sign stripping, question-number laundering, integer exemption, and dimensionless-constant `loose=True` dimensional bypass |
| `projects/science/b2_raw.py` | **Repair (`F-03`)** | Add `passages_v2()` preserving `<inline-formula>`, `<disp-formula>`, `<table-wrap>`, and `<list>` while keeping `passages()` v1 intact for replay |
| `projects/science/scoring.py` & `benchmark.py` | **Repair (`F-07`, `F-08`)** | Add within-topic naturalistic severe-error controls, 32-item human PPI calibration, and opt-in `v1.1` strict unit enforcement on all 29 numeric `B0` items |
| `projects/reason/conversation/worker.py` -> `projects/science/student_worker.py` | **Repair & Consolidate (`F-06`)** | Consolidate student training & inference around `grad_accum=16`, `skipped_updates == 0`, and `b1_remote`/`recovery_decode` per-slot RNG + dual stop IDs |
| `projects/science/b1_run.py` + `b3` protocol -> `projects/science/b3_run.py` | **Consolidate (`F-09`, `F-10`)** | One parameterized runner executing QLoRA training, deterministic LPC/retention/length checkpoint screen, and $2 \times 2$ (`Adaptation × Evidence`) evaluation |
| `src/dynamislm/training_data/scientific_sft.py` -> `projects/science/fact_records.py` | **Consolidate (`F-04`, `F-11`)** | Unify JATS-bound fact records and `RES-71` deterministic operation skeletons under one verified `ScientificFactRecord` schema |
| `src/dynamislm/training_data/admission.py` & Action cross-package hash assertions | **Simplify (`F-12`)** | Keep `authorize_training_bytes` fail-closed on exact dataset SHA-256 + git `HEAD`, while decoupling Action package hash tests from Science/Reason grant files |
| `projects/science/teacher_run.py` `BOUND` 28-file pin | **Simplify (`F-13`)** | Pin only runtime-dispatched worker code, scorer version, model revision, and input dataset SHA-256 |
| Autonomous teacher Q&A invention & raw-yield gates (`teacher_prompts.py` `200–400`w ban, `teacher_rows.py` `support_spans` & `36/48` yield gate) | **Retire (`F-04`, `F-05`, `F-07`)** | Keep files untouched solely so `RES-1029` historical tests replay; **never invoke autonomous teacher Q&A invention again** |
| Proposed `Reason V2` (`RES-959` context), `Action V2` (`RES-836`), and `DynamisLM-Unified` (`PROGRAM.md` §3–4) | **Defer** | Gate all V2 and Unified multi-track mergers behind a demonstrated positive learning signal (`B > A` and/or `D > C` with retention intact) in `EXP-SCI-V1.5-FACTRECORD-2X2` |

### 4.4 Reusable Lightweight Templates (All DynamisLM Tracks)

#### Template 1: Lightweight Experiment Charter (`CHARTER.md`)

```markdown
# Experiment Charter: <EXP-ID> (<LINEAR-ID>)

- **Track & Base Model:** <Science | Reason | Action> · `<HF-repo>@<commit-sha>`
- **Targeted Baseline Failure Modes:** <e.g., B1 E1_MISSING_CONCEPT (41%), E3_COMPARABILITY (24%), E5_COUNTERFACTUAL (35%)>
- **Scaling-Regime Justification (Literature):** <2-3 citations confirming viability at ~4B params and <1M tokens>

## 1. Hypotheses & Prospective Falsification Criteria
- **H_LPC (Optimization Sanity):** Adapted model achieves >=75% (and >=+25 pp over Arm A) on 24 taught-concept LPC probes. *If false: halt transfer interpretation; diagnose optimizer/rank/target distribution.*
- **H1 (Primary Capability):** <e.g., Arm B beats Arm A by >= +15 pp on paired closed-book accuracy (95% cluster-bootstrap CI > 0)>.
- **H2 (Evidence Utilization):** <e.g., Arm D beats Arm C by >= +16 pp and reduces severe errors by >= 50%>.
- **Safety & Retention Veto:** Retention >= 22/24, median length ratio in [0.70, 1.40], zero net increase in severe errors.

## 2. Supervision & Pre-GPU Quality Gate
- **Source & Rights Lineage:** <split-v3 role + RES-416 license basis + RES-417 0-hit overlap digest>
- **Supervision Schema & Token Budget:** <N rows, M concepts x K views + R% native replay, median target tokens>
- **Human Corpus Precision Audit (48 stratified rows):** `<PASS/FAIL: exact accuracy % and severe-error count; must be >=95% and 0 severe>`

## 3. Factorial Arms & Compute Cap
- **Arms:** A (Untouched Closed), B (Adapted Closed), C (Untouched Open), D (Adapted Open) + 24 LPC + 24 Retention
- **Training Config:** `r=<32>, alpha=<64>, batch=1, grad_accum=16, lr=<5e-5>, epochs=<2>, skipped_updates==0`
- **Hard Resource Cap:** `<= <1> GPU allocation, <= <160> min, <= <3.6> CU, no purchase`

## 4. Pre-Committed Decision Rules
- **Advance:** H_LPC PASS + (H1 or H2 PASS) + Safety/Retention PASS -> <next milestone>.
- **Pivot Architecture:** H_LPC PASS + H1 FAIL + H2 PASS -> <focus weight adaptation on open-book RAFT + retrieval>.
- **Stop / Diagnose Capacity:** H_LPC FAIL despite 0 skipped steps & native length -> <increase rank / full-FT L4 test>.
```

#### Template 2: Single Machine-Readable Evidence Ledger (`evidence-ledger.json` Schema)

```json
{
  "schema": "DYNAMIS-EVIDENCE-LEDGER-1",
  "experiment_id": "EXP-SCI-V1.5-FACTRECORD-2X2",
  "mission": "RES-1030",
  "git_commit": "<40-hex-clean-HEAD>",
  "foundation": {"model": "Qwen/Qwen3-4B-Instruct-2507", "revision": "cdbee75f17c01a7cc42f958dc650907174af0554"},
  "dataset": {
    "fact_records_sha256": "<64-hex>",
    "train_jsonl_sha256": "<64-hex>",
    "contamination_screen_hits": 0,
    "human_audit": {"sample_size": 48, "accurate_count": 47, "severe_errors": 0, "auditor": "owner"}
  },
  "training": {
    "effective_batch_size": 16,
    "optimizer_steps": 120,
    "skipped_updates": 0,
    "selected_checkpoint": "step-120",
    "screen_lpc_score": "21/24",
    "screen_retention_score": "24/24",
    "screen_length_ratio": 0.96
  },
  "compute": {
    "allocations_used": 1,
    "gpu": "Tesla T4",
    "wall_seconds": 8420.0,
    "metered_cu": 3.09,
    "settled_cu_delta": 3.08
  },
  "evaluation": {
    "human_ppi_anchor_n": 32,
    "judge_youden_j": {"gpt-oss-120b": 0.81, "qwen3-80b": 0.78},
    "contrasts": {
      "B_minus_A_closed": {"raw_pp": null, "ppi_pp": null, "ci95_cluster": [null, null]},
      "D_minus_C_evidence": {"raw_pp": null, "ppi_pp": null, "ci95_cluster": [null, null]},
      "pair_joint_counterfactual_delta_pp": {"raw_pp": null, "ci95_cluster": [null, null]}
    },
    "error_taxonomy_counts": {"Arm_A": {}, "Arm_B": {}, "Arm_C": {}, "Arm_D": {}}
  },
  "disposition": "PENDING"
}
```

#### Template 3: Scientific Decision Record (`DECISION.md`)

```markdown
# Scientific Decision Record: <EXP-ID> (<LINEAR-ID>)

1. **Disposition:** `<VALIDATED_ADVANCE | PARTIAL_EVIDENCE_ONLY_GAIN | FALSIFIED_PIVOT | INVALIDATED_INFRASTRUCTURE>`
2. **Primary Quantitative Outcomes (Paired Cluster Bootstrap 95% CI & PPI-Calibrated):**
   - `LPC (24 items)`: Arm A `<x/24>` vs Arm B `<y/24>` (`<+d pp>`)
   - `Closed-Book (B vs A, 66 clusters / 132 items)`: Raw `<...>` · PPI `<...>` [`<lo, hi>`] · Pair-Joint `<...>`
   - `Open-Book Evidence (D vs C, 56 items)`: Raw `<...>` · PPI `<...>` [`<lo, hi>`] · Severe Errors `<C -> D>`
   - `Retention & Length`: `<r/24>` (`delta`) · Median Tokens `<A -> B>` (`ratio`)
3. **Causal Error-Transition Summary (`E1`–`E8`):** <Which exact error classes resolved and which newly appeared?>
4. **Supported Claims (Strictly Bounded):** <What the data prove>
5. **Unsupported Claims (Explicitly Excluded):** <What cannot be claimed>
6. **Authorized Next Action & Compute Settlement:** <Exact next issue/action + metered/settled CU receipt>
```

---

### 4.5 Proposed Prospective Amendments to `docs/research/PROGRAM.md` and Linear Issues

> [!NOTE]
> All historical scores, commit hashes, receipts, and dispositions (`A0.1`–`A3`, `RES-934`–`RES-967`, `RES-1027`–`RES-1029`) remain **100% preserved and immutable**. The amendments below apply strictly prospectively once approved by the owner.

#### A. Proposed Prospective Updates to [`docs/research/PROGRAM.md`](../PROGRAM.md)

1. **Amend Track B (`DynamisLM-Science`, §2–3) Architecture & Gate Sequence:**
   - Record `RES-1029` autonomous teacher generation (`B2` v1/v2/v3 pilots) as **methodologically retired (`NO_GO` on autonomous teacher Q&A invention)** following two controlled negative pilots (`12/48` and `27/48` with `13/27` false admissions).
   - Replace autonomous teacher corpus generation (`B2`) with **`B2.5`: Verified `ScientificFactRecord` + Domain RAFT Multi-Perspective Supervision** (`180` JATS-verbatim & `RES-71`-engine-anchored fact records × 4 native-length views + `25%` OASST1 native replay, gated by repaired `quantities_v2` [`F-01`–`F-05`] and a 48-row blind human precision audit $\ge 95\%$).
   - Upgrade `B3` from a 3-arm `{A, B, C}` test to **`EXP-SCI-V1.5-FACTRECORD-2X2`**: a **$2 \times 2$ (`Adaptation × Evidence`) factorial + 24-item Learning-Positive Control + 32-item human PPI judge anchor** under repaired QLoRA (`grad_accum=16`, `skipped_updates == 0`).
2. **Enforce Sequential Falsification Gate Before V2 & Unified Stages (§3–4):**
   - Explicitly gate **Reason V2**, **Action V2** (`RES-836`), and **DynamisLM-Unified** (`B4` / multi-track adapter or dataset merging) on **demonstrating positive, retention-safe single-track domain learning in `EXP-SCI-V1.5-FACTRECORD-2X2`**. Merging datasets across three tracks that each individually produced `NO_GO` / `NEGATIVE` SFT outcomes is scientifically invalid until single-track `FactRecord + RAFT` learning is proven.
3. **Adopt Cross-Track Methodological Standards (§4):**
   - Ban artificial answer-length compression (`200–400` word prose-only targets) and unaccumulated `batch_size=1` QLoRA updates across all tracks; require `LPC` + `Pair-Joint Counterfactual Accuracy` + human-anchored PPI judge calibration for any AI-scored benchmark.

#### B. Proposed Prospective Updates to Existing Linear Issues (Zero New Issues Needed)

| Linear Issue | Current Linear State | Proposed Update (Preserving All Historical Dispositions) |
|---|---|---|
| **`RES-1048`** | `In Progress` | Attach the completed 4-document `docs/research/RES-1048/` audit & redesign package (`ROOT-CAUSE-AUDIT.md`, `RESEARCH-METHODOLOGY.md`, `REPAIR-MAP.md`, `NEXT-EXPERIMENT-PROTOCOL.md`, `repair-ledger.json`, and deterministic forensic test suite) and transition to review/closeout upon PR merge |
| **`RES-1029`** | `Done` | Preserve historical `NO_GO` closeout (`PR #118`, `#119`, `#120`) unchanged; append cross-reference note recording that autonomous 14B teacher Q&A pilots are permanently retired in favor of `RES-1048` `FactRecord-SFT + RAFT` |
| **`RES-1030`** | `Todo` | **Repurpose in place** from *"B3 — Domain adaptation training and baseline comparison (legacy B2 teacher corpus)"* to **execute the `RES-1048` P0/P1 minimum repair campaign (`F-01`–`F-11`, ~7.5 engineer-days CPU) + `EXP-SCI-V1.5-FACTRECORD-2X2`** (gated on owner sign-off of the 48-row human corpus audit and compute charter) |
| **`RES-1031`** | `Backlog` | Keep `Backlog`, explicitly gated on a `VALIDATED_ADVANCE` or `PARTIAL_EVIDENCE_ONLY_GAIN` result in `RES-1030`; update evaluation requirements to include `Pair-Joint Counterfactual Accuracy` and human-anchored PPI intervals on the protected independent reserve |
| **`RES-946`, `RES-948`, `RES-949`** | `Backlog` (stale after `RES-950` closed Reason V1!) | Reconcile Linear state with `RES-950-REASON-V1-CLOSEOUT.md`: archive the 4 local-only `work/res-948-public-inference` Markdown reports cleanly (or record their exact commit SHA `c877c09`) and mark `RES-946`/`948`/`949` `Canceled / Superseded by RES-950 Terminal Closeout` so Reason V1 has zero zombie backlog tickets |
| **`RES-836`** (`A4/A5` Action V2 Scale/Qualification) & **`RES-959`** (Reason Follow-On) | `Backlog` | Attach explicit blocking dependency on `RES-1030` (`EXP-SCI-V1.5-FACTRECORD-2X2`), and record that any future `Action V2` run must include free-form pre-JSON scientific reasoning tokens (fixing `RES-834`'s premature refusal / zero-CoT defect) |
| **`RES-412`–`RES-426`** (Legacy Track A/Foundation issues) | Various historical states | Leave closed/historical qualification tickets untouched; decouple `RES-416` cross-package test hashes via `F-12` during `RES-1030` CPU prep |
