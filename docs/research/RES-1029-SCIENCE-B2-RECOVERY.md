# RES-1029 Science B2 corpus recovery

## Decision and scope

This CPU recovery started from `80545638a09696fec5f5bcabff0cac0e9890f23a`,
the verified main merge of [PR #117](https://github.com/Litju/DynamisLM/pull/117).
It isolates new preparation artifacts from the original [B2 study](RES-1029-SCIENCE-B2.md).
Science V1 remains the active stage of the [research program](PROGRAM.md).
RES-1030 is blocked on an independently authored instruction corpus and exact-byte
admission. No model or training allocation was used for this recovery.

The historical named corpus had 123 training and 8 validation examples. The
full corpus had 448 training and 51 validation examples, 240,968 serialized
training tokens and 212,248 supervised training tokens. Claude authored the
examples. The old rows, authoring packets, manifests, reports, scores and
B3 protocol remain historical evidence. The recovery screens old prompts and
answers as exclusions. Its text comes from original articles. The current
Anthropic Usage Policy requires prior authorization for training models with
its outputs. [Anthropic Usage Policy](https://www.anthropic.com/legal/aup)

## Source acquisition and attribution

The preparation starts with 43 publications from the previous
[DynamisRAG acquisition](RES-1029-SCIENCE-B2.md#sources-and-rights) and reuses
the exact local Europe PMC JATS bytes. PMC5112263 and PMC10115716 are excluded
from both splits because the frozen bank cites them. The potential starting
pool is 41, before integrity and eligibility checks.

PMC10680285 carries article-level CC BY 4.0. Its separate CC0 waiver applies to
underlying data. The publisher's own licence text is carried with the deposited
version of record. PMC5263151's publisher copyright statement links to CC BY
4.0. CC BY requires attribution, a licence reference and an indication of
changes. Attribute each passage to its article's authors, journal and DOI and
retain the source-byte digest. The staged transformations are JATS prose
extraction, whitespace normalization, filtering and deduplication.
[Springer Nature article](https://link.springer.com/article/10.1186/s13102-023-00771-8)
[Springer Nature version of record in PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10680285/)
[Frontiers copyright statement](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2017.00016/full#copyright)
[CC BY 4.0 legal code](https://creativecommons.org/licenses/by/4.0/legalcode.en)

The intended use is private preparation and scientific review of candidate
domain-adaptation material. An article licence recorded here has no authority
to issue a production RES-416 grant. Production admission remains empty.
Source identity, version notices, author attribution and the split assignments
are bound in [the recovery source manifest](../../projects/science/b2/recovery-sources.json).

The PubMed batch metadata snapshot matched DOI, PMCID and PMID for all 43
sources. It confirmed an erratum on PMC11127892. This source is quarantined
until someone reviews the affected version and scientific scope. Two
potential retraction links point to notices for different articles.
PMC13364619 and PMC9322915 are quarantined pending resolution. PMC12640931
discloses GPT-4o prose edits and is excluded because the exact unedited
writing is unavailable. The external snapshot does not prove publisher
status is current after the date of the check.
[PubMed E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25501/)

## Data card

| Stage | Articles | Passages | Pinned tokenizer tokens |
| --- | ---: | ---: | ---: |
| Extracted prose before overlap and deduplication | 37 | 1,327 | 270,863 |
| Retained raw train | 36 | 945 | 165,153 |
| Retained raw validation | 1 | 25 | 5,013 |
| Retained raw total | 37 | 970 | 170,166 |
| Eligible instruction | 0 | 0 | 0 |

The exclusions withheld 355 passages for 480 lexical or frozen-concept-cue
findings. None had an exact exclusion digest match. Two further passages were
same-split duplicates. Retained passages span 2 to 1,630 tokens, and total
retained prose per publication spans 880 to 12,934 tokens. The largest
publication contributes 7.6% of retained tokens. The largest five contribute
26.4%. Source-family and domain totals overlap when an article has multiple
family tags. They describe inventory coverage, with no implication that every
required method or finding in that domain is present. The
[recovery corpus report](../../projects/science/b2/recovery-corpus-report.json)
contains these totals, the full domain projection and the exact private
file digests.

The builder recomputes the three connected components of the declared family
graph before reading prose. Two are assigned to train, including the
five-source modelling and energy component that contains the only registered
training-load-response source. The isolated validation component is a single
nutrition study. The split establishes separation for the declared families.
Its validation coverage is inadequate to assess adaptation across the domain.

The population varies by publication. A source record identifies a paper
and exact revision, and a passage identifies its section and position in that
paper. A passage about athletes under a particular test protocol carries the
applicability of that study. It cannot by itself justify a claim about a
different sport, age, sex, competition level, measuring system or intervention.
Article prose can contain conflicting results or disputed interpretations.

The extraction and screening report is the mechanical evidence for source
bytes, structure, frozen assignments, repeated text and partial lexical
overlap. It does not establish statistical validity, calculation or
dimensional correctness, absence of copied text below the matching bounds,
or population and protocol applicability. Scientific review of the exact
passages remains necessary before weight-training admission. In particular,
review context around removed paragraphs before building longer training
sequences. Rescreen any concatenated sequence against the exclusions because
paragraph-level checks cannot find a match crossing paragraph boundaries.
Passage token counts measure standalone prose and exclude chat
template, EOS, sequence packing and any retention material.

The exclusion screen binds the exact historical B0/B1 and repository
decision-record exclusion digest, and adds every historical B2 candidate
question and answer from the 15 archived input files. It uses B2's RES-417
exact and partial screen, plus casefolded partial matching and cues for
the 17 frozen benchmark-held-out concepts. Matches are withheld for review.
Semantic isolation is unverified. Prior Reason responses and qualification
reserves remain outside this read scope and neither supplied recovery
content. The B1 bank is exposed development evidence. The existing
production RES-417 exclusion commitment was not provisioned or altered.

## Instruction and B3 disposition

The available reproducible corpus is scientific prose. The eligible
instruction count is zero. Historical Claude instruction is excluded and
RES-402 repository examples are explicitly development-only. B0 calculation
references are scoring fixtures. The JATS inventory contains no tagged
question/answer records. Interrogative headings alone do not supply a
standalone question and a complete answer with its applicable context. Creating new exercises with a hosted model
or repurposing historical instruction would violate the authorized authoring
scope. Wrapping arbitrary paragraphs in generic prompts would also leave the
B1 method-applicability, metrology and claim-support errors unaddressed.

For a future B3, direct scientific SFT with a native retention mixture is
the conditional design. It lets the study target the failure modes while
keeping the evidence-provided comparator, and requires less execution evidence
than a two-stage campaign with an additional direct SFT control. The
[recovery protocol](../../projects/science/b2/b3-recovery-protocol.json)
retains the prior development gain and retention thresholds, adds a matched
no-new-severe-errors gate and requires rights and validation evidence before
a launch. B3 is currently NO_GO. Its training tokens, runtime and CU cannot
be determined from the raw token count alone. At the historical SFT rate
of 240 tokens per second, one exposure to the 165,153 available raw train
tokens would take about 11.5 minutes of processing. At half that assumed
rate it would take 22.9 minutes. This calculation leaves out packing,
validation and the direct SFT control, and DAPT throughput is unmeasured.
A direct-SFT comparison needs separately measured instruction and retention
exposures. B1-like generation of 158 comparable requests took about
26 minutes. At the observed generation rate, consuming every evaluation,
retention and independent behavior-screen cap would take about 183 minutes
and 4.03 CU before setup and training. This is a cap-exposure sensitivity at
a historical rate. A future execution needs its own allocation ceiling and
shutdown margin.

The smallest next authoring step is a privately staged, independently
authored pilot with exact rights and source attribution, complete native
scientific explanations, and a separately frozen concept-disjoint validation
and behavioral screen. Start with training-load modelling, football field
testing, exercise physiology and signal processing. Include test measurement
identity, units, signs, uncertainty and comparability decisions in the
explanations. The pilot must demonstrate scientific fidelity and rights
before sizing the full corpus or requesting execution. An open-weight
teacher remains a separate authoring decision.

## CPU reproduction

Run from the recovery checkout with the owner evidence store mounted. The
Qwen tokenizer snapshot may be cached separately, provided its bytes match
the pinned digest. The loader needs the specified B1 development inputs and
B2 historical candidate inputs exclusively for exclusion screening.

```bash
evidence="$HOME/.local/share/dynamislm-evidence"
b2="$evidence/RES-1029"
tokenizer="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554/tokenizer.json"
for name in recovery-raw-final recovery-raw-replay; do
  uv run --frozen --group tokenizer-check python -m projects.science.b2_raw \
    --manifest projects/science/b2/recovery-sources.json \
    --store "$b2/store-all" --tokenizer "$tokenizer" \
    --b1-evidence-root "$evidence/RES-1028" --b2-evidence-root "$b2" \
    --output "$b2/$name"
done
diff -qr "$b2/recovery-raw-final" "$b2/recovery-raw-replay"
sha256sum "$b2/recovery-raw-final/"{raw-train.jsonl,raw-validation.jsonl,report.json}
```

Use new output directory names when rerunning this procedure. Verify the
digests against the checked-in recovery report. The JATS and PubMed status
snapshot, recovered passages and per-passage exclusion audit are private.
