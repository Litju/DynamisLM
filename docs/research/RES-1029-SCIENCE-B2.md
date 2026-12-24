# RES-1029 — Science B2: source-grounded instruction corpus

## Authorization and scope

The owner accepted the B1 results and authorized B2 on 2026-12-24 (mission RES-1029, track DYNAMISLM_SCIENCE_B2, mode EXECUTION_CPU_ONLY). B2 was authorized to prepare a corpus from 13 named PMC articles, "subject to verified reuse rights, scientific relevance, provenance and contamination checks", and to "identify additional suitable CC BY / CC0 scientific articles where the existing corpus lacks coverage" and prepare their manifest "for consolidated admission".

B2 did not:

* allocate a GPU, purchase compute, train, or run any model;
* access protected evaluation material or sealed reserves;
* admit any source for training, or install a training grant. `registries/training_authority.json` is unchanged and empty.

The sealed B1 replies and grades were read only by the deterministic contamination screen. They are not training data.

Everything below is a proposal for the owner's consolidated decision. Training needs that decision.

## Result in brief

| | Named variant | Full variant |
|---|---|---|
| Sources | 13 owner-named (11 gate-verified, 2 manual rights) | 13 named + 30 candidates found in B2 |
| Admitted rows | 131 (123 train, 8 validation) | 499 (448 train, 51 validation) |
| Train tokens (prompt + answer + EOS) | 68,488 | 240,968 |
| Supervised tokens | 59,398 | 212,248 |
| Longest row | 852 tokens | 1,003 tokens |
| Median answer | 370 words | 362 words |
| Train file SHA-256 | `b290abf79144a7c020bfbfddd05ff5f9cd48d9d8aad3b5506b459c6618902d94` | `cac04bca7afc51df95a83902e15456f926c451ab116aaf0f95f8764eea6bf847` |
| Validation file SHA-256 | `749529a31fe2234b311c78ccbc0b090e908a4074f5516be6a1813a4d77391c20` | `62a5cb4774b0be8f8b505a5e47dcebc6af9e51be0e5f12468aa9c89ee64ad038` |

The mission's target was "about 600–1,200 reviewed examples if source capacity genuinely supports that volume". B2 reached 499.

* It did not inflate the count with paraphrases or numerical variants.
* 90 of the 589 authored rows were removed: 29 for scientific errors, 61 for held-out leakage or benchmark contamination.
  The 589 count includes 12 rows rejected at first review and deleted before the build, so the build report counts 577 authored rows (`rows_authored`), of which 499 were admitted.
* The named sources alone support about 130 rows. They are mostly plyometric training studies, which explains why candidate sources were needed for the domains where B1 was weak.

## Code and committed artefacts

| Path | What it is |
|---|---|
| `projects/science/b2_corpus.py` | The rights manifest check, JATS text extraction, row checks, RES-417 contamination screening, near-duplicate detection, review and disposition gating, the validation split, the deterministic build, and the CLI. It trains nothing and calls no model. |
| `tests/test_res1029_science_b2.py` | 66 tests, including adversarial ones. They cover tampered bytes, licences outside the policy, inferred licences, undeclared or stale bank citations, brevity demands, empty questions, copying, all 17 held-out cue groups, equality with RES-417 screening on 400 random pairs (empty texts included), reviews bound to other bytes, stray dispositions, retention prompts copied from the bank, CLI refusal of in-repository output, overwriting and a missing sealed screen, and manifest DOI/PMID that differ from the article's own JATS. |
| `projects/science/b2/sources.json` | The source and attribution manifest (RES1029-SOURCES-1) for 43 sources. |
| `projects/science/b2/concept-split.json` | The frozen held-out concept split (RES1029-SPLIT-1), SHA-256 `e82d1932…07ad`. |
| `projects/science/b2/retention-prompts.json` | 96 general retention prompts (RES1029-RETENTION-1). A test shows they are clear of every bank text. |
| `projects/science/b2/corpus-report.json` | The build report (RES1029-CORPUS-1). It holds row ids, per-row SHA-256, findings, dispositions counts, statistics and digests, but no row text. |
| `projects/science/b2/b3-protocol.json` | The frozen B3 comparison protocol, status `PROPOSED_NOT_AUTHORIZED`. |

The rows, source bytes, extracted texts, reviews, dispositions and built files stay outside Git in the owner's evidence store at `~/.local/share/dynamislm-evidence/RES-1029/`. The exact build inputs are frozen in `build-v1-inputs/` with `SHA256SUMS` (26 files: 15 row files, the reviews, the dispositions and 9 sweep files) and the outputs in `build-v2/`. `build-v1/` is the superseded first build: its four training and validation files are byte-identical to `build-v2/`, and only its report differs (it predates the bank-citation fields).

### Reproduction

```bash
E=~/.local/share/dynamislm-evidence/RES-1029; R=~/.local/share/dynamislm-evidence/RES-1028; I=$E/build-v1-inputs
uv run --frozen python -m projects.science.b2_corpus --store $E/store-all \
  --rows $I/named-A{1,2,3,4}.jsonl $I/cand-C{1,2,3,4,5,6,7,8,9,10,11}.jsonl \
  --reviews $I/final-reviews.json --dispositions $I/dispositions.json \
  --sealed $R/b1/closed_book.jsonl $R/b1/evidence.jsonl $R/b1/retention.jsonl $R/grading/reviewer-*.jsonl \
  --output /some/new/directory/outside/git
```

With the final code, two further builds from the frozen inputs into fresh directories each reproduced all five `build-v2/` files byte for byte, and its report is the committed `corpus-report.json`. The CLI requires `--sealed`, fails if the sealed files yield no text, records exclusion counts by kind (bank 553, decision records 55, sealed 542), refuses an output inside the repository, refuses to overwrite, and checks every source's XML and extracted-text SHA-256 against the manifest before reading it.

## Sources and rights

### Rights gate

Every source went through the unchanged DynamisRAG rights gate (`corpus.rights`, revisions `original-jats-cc-1` / `human-performance-1`, Litju/DynamisRAG at `78f1307`). The gate reads:

* the article's own JATS licence element;
* Europe PMC's repository metadata;
* the scope rule, which requires original human evidence and a research or review article.

`check_sources` accepts only CC BY 2.0/3.0/4.0 and CC0 URIs. `license_uri` is kept verbatim from the JATS; only `http`/`https` are treated as the same. Where the JATS carries no URI, `license_uri` is null and any URI inferred from elsewhere is recorded separately as `inferred_license_uri`; only a NAMED_MANUAL source may rest on an inferred URI.

Gate outcomes:

* **NAMED (11):** gate-verified.
* **NAMED_MANUAL (2):** refused by the automatic gate. Both are flagged for independent rights review and shown in the decision below.
  * **PMC10680285:** its licence element carries two URIs. The article is CC BY 4.0; the second URI is the CC0 waiver for data.
  * **PMC5263151:** "CC BY" with no URI in the JATS (`license_uri` null). The publisher's policy and DynamisRAG's research-edition licence record give CC BY 4.0, recorded as `inferred_license_uri`.
* **CANDIDATE (30):** gate-verified, found by Europe PMC search (open access, full text, CC BY/CC0, English, 2010–2026). 56 candidates were fetched; 26 were refused and are excluded (listed below).

### Provenance

* **Recorded hashes:** 11 of the 13 named articles match the RES-143 or DynamisRAG recorded hashes.
* **Upstream revisions:** PMC9691012 and PMC13707224 now differ from their recorded bytes. Europe PMC has revised them, and the original bytes are not on this machine. The current bytes are used, were re-gated, and both hashes are in the manifest.
* **Extraction:** text comes from the JATS body, tables and figure captions. Back matter (references, funding, ethics, declarations) is dropped.

### Admitted and proposed sources

Rows are full-variant admitted rows. "Validation" marks a whole source (every row of that PMCID, not a concept family) held out of training by salted hash (`RES-1029|validation|`), drawn within each variant. It is never chosen by content.

| PMCID | Tier | First author, year | Title | Licence | Rows | Families |
|---|---|---|---|---|---|---|
| PMC10117840 | NAMED | Nichols 2023 | Micronutrient supplement intakes among collegiate and masters athle… | CC BY 4.0 | 10 | nutrition_health |
| PMC10780924 | NAMED | Torres-Banduc 2023 | Impact of Starting Knee Flexion Angle on Muscle Activity and Perfor… | CC BY 4.0 | 9 | plyometric_training, emg_biomechanics |
| PMC12640931 | NAMED | Fan 2025 | A mini-review of mathematical methods in sprint performance | CC BY 4.0 | 8 | sprint_performance, modelling |
| PMC12791081 | NAMED | Ito 2026 | Exploring Sprint Kinematics in American Football Athletes After Ant… | CC BY 4.0 | 7 | sprint_performance, injury_return_to_sport |
| PMC12819620 | NAMED | Teng 2026 | Biomechanical insights into carbon plate geometry in running shoes … | CC BY 4.0 | 11 | sprint_performance, running_biomechanics |
| PMC13042950 | NAMED | McGarrigal 2026 | Effect of Plyometric Training on Vertical Jump Height in Pre‐Peak H… | CC BY 4.0 | 14 | plyometric_training, jump_testing, youth_development |
| PMC13364619 | NAMED | Zhang 2026 | Effects of standalone plyometric training on vertical jump and line… | CC BY 4.0 | 14 | plyometric_training, meta_analysis_methods |
| PMC13375495 | NAMED | Cheng 2026 | Biomechanical adaptations of kicks following vertical and single-le… | CC BY 4.0 | 11 | plyometric_training, emg_biomechanics |
| PMC13416682 | NAMED | Genç 2026 | Effects of 8-week plyometric training program on balance, reaction … | CC BY 4.0 | 8 (named validation) | plyometric_training, training_studies_methods |
| PMC13707224 | NAMED | Büyükkaya 2026 | Effects of Elastic-Band Resistance and Plyometric Training on Serum… | CC BY 4.0 | 8 | plyometric_training, exercise_biochemistry |
| PMC9691012 | NAMED | Romero 2022 | Effects of Fatigue Induced by Repeated Sprints on Sprint Biomechani… | CC BY 4.0 | 10 | sprint_performance, fatigue |
| PMC10680285 | NAMED_MANUAL | Ali 2023 | Effect of plyometric versus complex training on core strength, lowe… | CC BY 4.0 | 9 | plyometric_training, training_studies_methods |
| PMC5263151 | NAMED_MANUAL | Hirayama 2017 | Plyometric Training Favors Optimizing Muscle–Tendon Behavior during… | CC BY (no version in JATS; 4.0 inferred) | 12 | plyometric_training, muscle_tendon_mechanics |
| PMC10115716 | CANDIDATE | Xu 2023 | A Systematic Review of the Different Calculation Methods for Measur… | CC BY 4.0 | 8, bank-cited (S07) | jump_testing, measurement_methods |
| PMC10356687 | CANDIDATE | Thurlow 2023 | The Acute Demands of Repeated-Sprint Training on Physiological, Neu… | CC BY 4.0 | 14 | repeated_sprint, fatigue, meta_analysis_methods |
| PMC11127892 | CANDIDATE | Hooren 2024 | The Relationship Between Running Biomechanics and Running Economy: … | CC BY 4.0 | 17 | running_biomechanics, running_economy, meta_analysis_methods |
| PMC11561012 | CANDIDATE | Eythorsdottir 2024 | The Battle of the Equations: A Systematic Review of Jump Height Cal… | CC BY 4.0 | 12 | jump_testing, measurement_methods |
| PMC11592714 | CANDIDATE | Musat 2024 | Diagnostic Applications of AI in Sports: A Comprehensive Review of … | CC BY 4.0 | 10 | modelling, injury_prediction |
| PMC11991301 | CANDIDATE | Holmberg 2025 | The Reliability of 20 m Sprint Time Using a Novel Assessment Techni… | CC BY 4.0 | 5 | sprint_performance, reliability_validity |
| PMC12106594 | CANDIDATE | Asimakidis 2025 | Assessment of Aerobic Fitness and Repeated Sprint Ability in Elite … | CC BY 4.0 | 14 (full validation) | field_fitness_testing, repeated_sprint |
| PMC13517217 | CANDIDATE | Adlou 2026 | A Multivariable Decision Rule for Weight-Rocking-Driven Onset Detec… | CC BY 4.0 | 12 | signal_processing, jump_testing |
| PMC3916920 | CANDIDATE | Sinclair 2013 | Digital Filtering of Three-Dimensional Lower Extremity Kinematics: … | CC BY 3.0 | 10 | signal_processing |
| PMC5112263 | CANDIDATE | Čović 2016 | Reliability, Validity and Usefulness of 30–15 Intermittent Fitness … | CC BY 4.0 | 7, bank-cited (F02) | field_fitness_testing, reliability_validity |
| PMC5310862 | CANDIDATE | Iaia 2017 | Short- or long-rest intervals during repeated-sprint training in so… | CC BY 4.0 | 9 | repeated_sprint, training_studies_methods |
| PMC5371646 | CANDIDATE | Jones 2017 | The ‘Critical Power’ Concept: Applications to Sports Performance wi… | CC BY 4.0 | 18 | energy_systems, modelling |
| PMC5969005 | CANDIDATE | McMahon 2017 | Sex Differences in Countermovement Jump Phase Characteristics | CC BY 4.0 | 10 | jump_testing, sex_differences |
| PMC6041409 | CANDIDATE | Schmitz 2018 | The Yo-Yo Intermittent Tests: A Systematic Review and Structured Co… | CC BY 4.0 | 10 | field_fitness_testing, reliability_validity |
| PMC6132493 | CANDIDATE | Dos’Santos 2018 | The Effect of Angle and Velocity on Change of Direction Biomechanic… | CC BY 4.0 | 16 | change_of_direction, running_biomechanics |
| PMC6238764 | CANDIDATE | Jiménez-Reyes 2018 | Relationship between vertical and horizontal force-velocity-power p… | CC BY 4.0 | 11 | force_velocity, jump_testing |
| PMC6593051 | CANDIDATE | Alcazar 2019 | On the Shape of the Force-Velocity Relationship in Skeletal Muscles… | CC BY 4.0 | 17 | muscle_mechanics, force_velocity |
| PMC6647095 | CANDIDATE | Losnegard 2019 | Energy system contribution during competitive cross-country skiing | CC BY 4.0 | 14 | energy_systems |
| PMC6851047 | CANDIDATE | Harper 2019 | High-Intensity Acceleration and Deceleration Demands in Elite Team … | CC BY 4.0 | 16 | match_demands, meta_analysis_methods |
| PMC6872694 | CANDIDATE | Haugen 2019 | The Training and Development of Elite Sprint Performance: an Integr… | CC BY 4.0 | 16 | sprint_performance, sprint_training |
| PMC6923302 | CANDIDATE | Falch 2019 | Effect of Different Physical Training Forms on Change of Direction … | CC BY 4.0 | 19 | change_of_direction, training_studies_methods |
| PMC7367986 | CANDIDATE | Grgic 2020 | Test–Retest Reliability of the One-Repetition Maximum (1RM) Strengt… | CC BY 4.0 | 12 (full validation) | reliability_validity, strength_testing |
| PMC7824153 | CANDIDATE | Merrigan 2020 | Identifying Reliable and Relatable Force–Time Metrics in Athletes—C… | CC BY 4.0 | 7 (full validation) | reliability_validity, strength_testing |
| PMC7850492 | CANDIDATE | Lindberg 2021 | Force-velocity profiling in athletes: Reliability and agreement acr… | CC BY 4.0 | 8 | force_velocity, reliability_validity |
| PMC8046881 | CANDIDATE | Eetvelde 2021 | Machine learning methods in sport injury prediction and prevention:… | CC BY 4.0 | 12 | modelling, injury_prediction |
| PMC8271607 | CANDIDATE | Crenna 2021 | Filtering Biomechanical Signals in Movement Analysis | CC BY 4.0 | 13 | signal_processing |
| PMC8799698 | CANDIDATE | Imbach 2022 | Training load responses modelling and model generalisation in elite… | CC BY 4.0 | 18 (full validation) | modelling, training_load_response |
| PMC8950744 | CANDIDATE | Alba-Jiménez 2022 | Trends Assessing Neuromuscular Fatigue in Team Sports: A Narrative … | CC BY 4.0 | 13 | fatigue, neuromuscular_monitoring |
| PMC9322915 | CANDIDATE | Ghaffari 2022 | Criterion Validity of Linear Accelerations Measured with Low-Sampli… | CC BY 4.0 | 9 | signal_processing, wearable_sensors |
| PMC9865236 | CANDIDATE | Anicic 2023 | Assessment of Countermovement Jump: What Should We Report? | CC BY 4.0 | 11 | jump_testing, neuromuscular_monitoring |

### Candidates refused by the gate (excluded)

| PMCID | Gate reason |
|---|---|
| PMC11290608 | original human population evidence absent |
| PMC11379640 | original article is not research or a review |
| PMC3005844 | missing or ambiguous original license URI |
| PMC3360667 | missing or ambiguous original license URI |
| PMC3807849 | missing or ambiguous original license URI |
| PMC3994566 | missing or ambiguous original license URI |
| PMC4448847 | original human population evidence absent |
| PMC4589117 | missing or ambiguous original license URI |
| PMC4624940 | original human population evidence absent |
| PMC4689850 | missing or ambiguous original license URI |
| PMC4742505 | original human population evidence absent |
| PMC5033582 | original human population evidence absent |
| PMC5742273 | missing or ambiguous original license URI |
| PMC5907942 | original human population evidence absent |
| PMC6046462 | missing or ambiguous original license URI |
| PMC6066218 | original human population evidence absent |
| PMC6162675 | original human population evidence absent |
| PMC7278016 | original human population evidence absent |
| PMC8584022 | original human population evidence absent |
| PMC8894528 | original article is not research or a review |
| PMC9188361 | original human population evidence absent |
| PMC9353623 | missing or ambiguous original license URI |
| PMC9442771 | missing or ambiguous original license URI |
| PMC9748505 | original human population evidence absent |
| PMC9784779 | original human population evidence absent |
| PMC9970662 | original human population evidence absent |

## How rows were made

* **Authors:** fresh-context Claude agents, one per article batch. Each followed a written brief and had no access to the repository, the bank, decision records, the evidence store or the web.
* **Row kinds:** concept, mechanism, method, interpretation, limitation and calculation.
* **Answers:** full natural explanations of 210–466 words, with no brevity or format demands. Each answer teaches assumptions and limitations, not just conclusions.
* **Grounding:** every row carries 1–4 verbatim support quotes of 6–40 words that the checker finds in the source text. Outside background is listed in `beyond_source`.
* **Mechanical row checks:** schema, length, self-reference, brevity demands, verbatim support, no run of 20 or more words copied from the source, and question near-duplicates (4-gram Jaccard ≥ 0.5).

### Review

Review is AI review: advisory reasoning, not deterministic authority. It is bound to bytes.

1. A first independent reviewer reads each source in full, checks every number, recomputes every calculation, and judges correctness, grounding, teaching quality, held-out leakage and form. Verdicts are ACCEPT, REVISE or REJECT.
2. The author fixes REVISE rows only. A script verifies that every ACCEPT row is byte-identical and every REJECT row is gone.
3. A second independent reviewer re-checks each revised row in full and may only ACCEPT or REJECT. A failed revision is dropped, never revised again.
4. Every verdict is stored with the SHA-256 of the canonical row. `accepted()` admits a row only with an ACCEPT on its exact current bytes.

Reviewers caught invented study details (sample sizes, settings, years), wrong mechanics, mis-stated statistics, and claims that reversed their source. Several reviewer corrections were themselves checked by recomputation, for example:

* the dual-pass Butterworth attenuation;
* that FP = FN when sensitivity equals precision;
* the 30–15 IFT equation.

### Source errors found and how rows handle them

The sources contain errors that rows either avoid or name explicitly. They are not taught as fact.

* PMC10117840: a vitamin A mg/µg unit slip and an iron figure of 105 mg where 65 mg is meant.
* PMC13042950: a mislabelled velocity column, weekly contacts summing to 140 rather than 160, and group-size and SD inconsistencies.
* PMC13375495: Cohen's d values that cannot be reproduced.
* PMC13416682: a balance-effect direction contradicted between sections.
* PMC6238764: a Pmax cell that copies F0, and a duplicated combined row.
* PMC11127892: shoe-standardisation counts that do not reconcile, and r² presented as an improvement in economy.
* PMC6851047: a deceleration SMD given as 0.42 in one place and 0.54 in another, and "20% more" where the counts give about 25%.
* PMC8046881: an F1 score called accuracy, and NOS scored out of 8 versus 9.
* PMC11991301: typical-error and MDC values that do not match its own limits of agreement. No row uses them.

## Contamination and duplication

`exclusion_texts` assembles 1,150 exclusion texts (SHA-256 `6aec5514…fe991`):

* every bank prompt, key point, severe error and evidence excerpt;
* the 24 bank retention probes;
* every repository decision record;
* every string of 8 or more words in the sealed B1 replies and both graders' judgments.

Every row part (question and answer) is screened against all of them with RES-417 semantics:

* exact digest → EXACT;
* LCS × 4 ≥ combined length, or a contiguous run of 8 or more tokens → MANUAL_REVIEW.

`processing._text` stops at 4,096 tokens, so B2 tokenizes in full and prunes exactly:

* a shared 8-gram goes straight to MANUAL_REVIEW;
* length and multiset bounds go to NONE;
* anything else goes to `processing._screen_pair`.

A test checks that this equals RES-417 on 400 random pairs, empty texts included; a pair with an empty side goes to MANUAL_REVIEW, as in RES-417, and `check_row` refuses a question shorter than three words.

| Screen | Findings | Outcome |
|---|---|---|
| Exact copies of any exclusion text | 0 | — |
| Shared-run overlaps (MANUAL_REVIEW) | 26 (25 on live rows) | 23 cleared, 2 upheld (1 more on an already rejected row) |
| Near-duplicate rows (question or answer 4-gram Jaccard ≥ 0.5) | 0 | — |
| Held-out lexical cues | 39 (38 on live rows) | 30 cleared, 8 upheld |

An independent checker ruled on each finding.

* **Overlaps:** the checker saw only the shared token run, never the sealed text.
* **Cleared overlaps:** generic phrases ("the vertical velocity of the centre of mass", "(p = 0.03)"), test names (IMTP, 30–15 IFT), and standard formulas that each row derives from its own source. The formulas are the percentage sprint decrement, MDC95 = 1.96·√2·SEM, the allometric-scaling definition and the Banister model. All of these touch exposed bank groups, which B3 reports separately as exposed.
* **Upheld overlaps:** PMC13416682-08 repeated the T02b key point "inconclusive rather than evidence of no effect", and PMC8950744-11 restated the N05a scenario. Both rows are removed.

### Sources the bank itself cites

Text screening cannot see that a training source is the same article the bank cites. The final review found two, and `check_bank_citations` now checks this mechanically: every source's DOI, PMID and PMCID (the DOI and PMID checked against the article's own JATS at build time) is matched against the bank's citation registry, and the build fails if the manifest's `bank_cited` field does not state exactly the matches.

* **PMC5112263** (Čović 2016) is bank source `covic2016`, cited by F02 (30–15 IFT). It contributes 7 full-variant train rows.
* **PMC10115716** (Xu 2023) is bank source `pmid:36940054`, cited by S07 (jump-height estimators). It contributes 8 full-variant train rows.

Both groups are exposed, so the unseen claim is unaffected, and no row copies a bank text. But B3 gain on F02 and S07 could come from studying the very articles the bank's answers rest on. The protocol therefore pre-registers them as source-seen: they are reported separately, and the net-gain criterion must also hold on the items outside them. The bank registry describes both as "citation only" for the bank itself; admitting them as B2 training sources is part of the owner decision below. The named variant contains no bank-cited source.

Decision records are excluded from the corpus entirely. They are screened as contamination sources and are never authored from.

## Held-out concepts

The frozen split holds out 17 of the bank's 48 concept groups as unseen. The draw was per domain, `max(1, round(n/3))`, with `random.Random(1029)`. The groups are:

| Group | Concept |
|---|---|
| B03 | System weight and integration error |
| B05 | Inverse dynamics |
| F05 | GNSS load |
| F06 | sRPE/ACWR |
| G03 | Integration drift |
| I02 | Taper/periodisation |
| M05 | Typical error/SWC |
| M06 | Cross-source comparability |
| N03 | SSC |
| N04 | RFD |
| P02 | VO2max determinants |
| P05 | Concurrent training |
| S03 | Load–velocity 1RM |
| S04 | Velocity devices |
| S06 | RSImod |
| T01 | Correlation vs agreement |
| T03 | Individual response |

Authors were told not to teach them, reviewers checked for them, and lexical cues flagged them. B2 then ran a fourth check after the disposition step showed that first-pass reviewers had missed 8 of 38 cued rows. Four independent checkers read every one of the 550 remaining accepted rows in full, looking for teaching that keywords miss.

The sweep removed 51 rows. Each is recorded as a REJECT bound to its bytes, with the quote and reason.

| Group | Rows (some rows have more than one group) |
|---|---|
| M06 | 33 |
| M05 | 12 |
| T01 | 12 |
| N04 | 1 |
| S04 | 1 |

Most of these were reliability and measurement-method rows that taught typical-error reasoning, correlation versus agreement, or "do not compare across devices" rules. They used ICC, CV and SEM vocabulary that no keyword catches. Rows were removed rather than moving their groups to exposed, so all 17 groups stay unseen for B3.

Two limits remain and are disclosed:

1. **Comparability cautions:** many admitted rows still carry a single-sentence caution that values from different devices or protocols are not interchangeable. The checkers judged these passing mentions. M06's "unseen" status is therefore weaker than the others.
2. **Overlap with exposed concepts:** reliability statistics (ICC, CV, SEM, MDC) are taught as reported study statistics. That is the exposed M03 concept, and it sits next to M05 and T01.

## Coverage

Full-variant train rows, 448 in all.

**By domain:**

| Domain | Rows |
|---|---|
| Statistics and methods | 107 |
| Biomechanics | 87 |
| Measurement | 50 |
| Modelling and training science | 38 |
| Football field testing | 36 |
| Exercise physiology | 35 |
| Signal processing | 33 |
| Neuromuscular | 26 |
| Strength and power | 23 |
| Nutrition and health | 13 |

**By kind:**

| Kind | Rows |
|---|---|
| Interpretation | 121 |
| Concept | 84 |
| Method | 79 |
| Mechanism | 69 |
| Limitation | 60 |
| Calculation | 35 |

**By concept family:** the largest families are plyometric training (85), jump testing (78), meta-analysis methods (61), sprint performance (57), modelling (48), training-study methods (45), running biomechanics (44), signal processing (44), fatigue (37), force–velocity (36), change of direction (35) and energy systems (32). The per-source and per-family counts are in `corpus-report.json`.

The named variant is narrower: 77 of its 123 train rows come from plyometric training studies.

## Data card

* **What it is:** single-turn English instruction rows (user question, assistant answer) in the native chat format. They explain sport and exercise science grounded in 43 CC BY articles. Each training line is `{"messages": [...]}`, sorted by row id.
* **Authorship:** questions and answers are AI-authored (Claude) from the article text, then AI-reviewed. They are not human-written or human-verified.
  * Whether the AI providers' terms permit using these generated rows to train another model has not been determined. As in RES-967, this is for the owner to decide (see below).
* **Attribution:** every row names its source PMCID. `sources.json` carries title, authors, journal, year, DOI, licence URI and rights note for each source.
* **Excluded by design:** textbooks, benchmark items and answers, B1 replies, reviewer judgments, decision records, protected material and sealed reserves. Each of these is used only as a contamination screen.
* **Known limits:**
  * The topic mix follows the sources; plyometrics is over-represented in the named set.
  * Answers inherit the sources' study designs: many are small, short-duration or single-team studies, which the rows themselves point out.
  * AI review can miss errors. Roughly one first-pass REVISE or REJECT per four rows shows the error rate before review.
  * The held-out guarantee rests on AI judgment, with the residual M06 limit above.
  * Dispositions are keyed by finding, not by row bytes. A row can only be admitted with an ACCEPT on its exact bytes, so a changed row needs a fresh review, but a cleared finding would carry over to that re-reviewed row.
* **Not for:** retrieval evaluation on the B0 bank, any claim of human-verified correctness, or redistribution outside the source licences' attribution terms.

## B3 protocol (frozen, proposed)

`projects/science/b2/b3-protocol.json` is frozen before any adapter or B3 reply exists, and a test pins it to the committed corpus report and retention prompts.

**Arms:**

* **A:** the untouched foundation. Its sealed B1 replies are reused.
* **B:** one fresh rank-16 QLoRA adapter, trained once, for one epoch, on the owner-chosen variant's train file plus a self-generated retention mixture. A answers the 96 retention prompts in the same allocation before training, and replies that do not end on EOS are dropped.
* **C:** A with the B0 evidence excerpt. Its sealed B1 evidence replies are reused.

**Training:** the unchanged `worker.train`, learning rate 1e-4 cosine, batch 1, `max_train_tokens` 2048, seed 1030. An 8-row smoke run comes first.

**Checkpoint screen (veto only):** the variant's validation loss must fall, and at most 2 of the 24 bank retention probes that A passes may fail for the adapter. Losses are counted, not netted against gains. The validation loss is source-held-out, not concept-held-out: concept families appear in both train and validation.

**Grading:** two calibrated reviewers grade blind on pooled, shuffled replies. Exposed and unseen groups are reported separately.

**Gain criteria** (all must hold, otherwise NO_CANDIDATE):

* B − A fully correct ≥ +8 of 96, with the concept-group cluster-bootstrap 95% lower bound above 0, and, for the full variant, the same on the items outside the source-seen groups F02 and S07;
* B not below A on the 48 b items;
* agreed severe errors in B at most A + 1;
* at most 2 retention probes lost;
* median reply length at least 0.7 × A;
* completion not below A.

**Other rules:**

* Gain beyond exposed concepts is claimed only if B − A on unseen items is positive with a bootstrap lower bound above 0.
* If B scores below C on the 38 matched items, B4 must recommend retrieval.
* There is one run, no tuning on the bank, and no second attempt without a new owner decision.

Continued pretraining stays deferred: B2 found no authorized raw-text capacity that would justify it.

## GPU cost (estimate)

Measured rates, not assumptions:

* **Training:** RES-967 trained 58,076 tokens in 241.6 s at batch 1, which is 240 tokens/s on the same model and trainer.
* **Generation:** B1 generated the same 158 requests in 1,550 s, 123,201 tokens at about 79 tokens/s aggregate, on a verified T4 at 1.32 CU/h. Setup took 98 s and peak reserved memory was 13.3 GB.

| Step | Expected (full) | Upper bound |
|---|---|---|
| Setup and model loads | 10 min | 10 min |
| A answers the 96 retention prompts | 8 min | 31 min (all hit 1,536 tokens) |
| Smoke run | 1 min | 1 min |
| Training: 241k corpus tokens plus about 40k retention tokens | 20 min (named: 8) | 27 min |
| Validation loss before and after | 2 min | 2 min |
| B replies to the 158 requests | 26 min | 39 min |
| **Total** | **about 67 min, 1.5 CU** (named: about 55 min, 1.2 CU) | **110 min** |

Longer rows than RES-967's are likely to train more efficiently per token, so the training estimate is conservative.

Memory: RES-967 peaked at 5.6 GB training on 340-token rows. B2's longest row is 1,003 tokens with gradient checkpointing, well inside a T4's 15 GB.

**Proposed caps:** one existing T4 allocation, no purchase, at most 120 minutes and 3.0 CU (120 minutes at the highest accepted rate of 1.5 CU/h), and an independent watchdog at 118 minutes. The watchdog sits above the 110-minute worst case because B replies run last; any reply not finished by then counts as not correct, as in B1. These are estimates only; no allocation exists.

## Consolidated owner decision

B2 needs one decision covering the following. Nothing is admitted or trained until it is made.

1. **Variant.** Choose one:
   * **Full:** the 13 named plus 30 candidate sources. Recommended: it covers the field-testing, physiology, signal-processing, modelling and methods domains where B1 was weak.
   * **Named:** the 13 named sources only, 123 train rows, mostly plyometrics. It is likely too narrow to move the B1 bank.
2. **Admit the 30 candidate sources.** All passed the automatic rights gate as CC BY 3.0/4.0 research or review articles with human evidence. Their full manifest entries are in `sources.json`. Two of them, PMC5112263 and PMC10115716, are articles the bank itself cites (F02 and S07); the protocol reports those groups as source-seen.
3. **Confirm the two manual-rights named sources.** PMC10680285 (two licence URIs, the article CC BY 4.0) and PMC5263151 (CC BY without a version). Excluding them removes 21 rows from either variant.

   Only `named` and `full` exactly as built are pinned. Any other choice, such as excluding these two sources, dropping the two bank-cited candidates, or admitting only some candidates, changes the training file. It needs a rebuild from the frozen inputs and a re-pinned protocol, reviewed and merged before any B3 reply exists.
4. **AI-authored training rows.** The rows are written and reviewed by Claude. Whether the providers' terms allow training another model on them is not determined; B2 does not decide it.
5. **Training and compute.** One B3 run under the frozen protocol, one T4 allocation, at most 120 minutes and 3.0 CU, no purchase. This needs a RES-416 grant pinned in `registries/training_authority.json` for the chosen variant's training file, which B2 did not install.

## Reason V1 archive

As the mission required, the historical unpushed Reason reports are preserved outside Git. They are in `~/.local/share/dynamislm-evidence/REASON-V1-ARCHIVE/` (mode 700), and `sha256sum -c SHA256SUMS` passes. The archive contains:

* the RES-947 report;
* a Git bundle of `work/res-948-public-inference` at `35c9d1c3`;
* the four RES-948 reports.

Reason V1 was not reopened.
