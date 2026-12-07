# DynamisLM Action SFT v1 data card

The V4 generator produces fictional athlete-performance requests and scientific-action targets for RES-833. Its purpose is to supervise selection of an analysis class, registered operation, request-local observation references, and explicitly requested claims on two axes. A target describes what the question asks and which evidence it refers to. Trusted Python separately decides whether the action can execute or the claim can be supported.

## Inputs and targets

Each row contains a system, user and assistant turn. The user turn comes from the deployed `BoundRequest.model_request()` and V3 renderer. It carries a question, positional `observation-N` aliases, visible scientific identities, dates, devices, values, units and the deployed host claim field. Synthetic scenario identifiers, gold actions, intent records, pair membership, split design and authorization outcomes belong in the audit sidecars. Use the chat files as supervised data and the sidecars for qualification.

- **S-hist** uses the deployed messages, tool schema and action grammar with all four action fields.
- **S-min** keeps each user message identical and removes `operation` from the research instruction, tool schema and target. The manifest carries the research tool schema. Reconstruct the full action with `operation_for` after validating the selected references. Complete `NONE` requires empty support and both claim axes empty. A syntactically valid projection can still be refused by the runtime.

Each split pairs both target versions by example ID. Counts describe underlying requests, with one target per request in each variant. The corpus manifest provides the seed, content hashes, tokenizer pin and exact file counts.

The retained release contains 5,799 TRAIN, 581 DEV and 291 DEV-OOD requests. Dataset files and the verified archive are under `E:\Data\Datasets\DynamisLM\DynamisLM-Action-SFT-v1`. The owner-only Drive copy has the same archive bytes. The proposed analysis classes cover absolute change, relative change and complete abstention. Lean's operation inventory covers the larger registered V3 enumeration. [Corpus manifest](../../experiments/a2/full-manifest-v4.json) · [Scientific report](A2-REPORT.md)

From the repository root, with the pinned tokenizer files in `/mnt/e/DynamisLM-A0/a01/tokenizer`:

```bash
uv sync --frozen --group tokenizer-check
uv run --no-sync python -m scripts.res833_a2_build pilot /tmp/res833-pilot-v4
uv run --no-sync python -m scripts.res833_a2_build full /tmp/res833-candidate-v4
uv run --no-sync python -m scripts.res833_a2_curate /tmp/res833-candidate-v4 /tmp/res833-full-v4
uv run --no-sync python -m scripts.res833_a2_audit /tmp/res833-full-v4/*.audit.jsonl
```

Use new output directories for regeneration. The full build checks the committed pilot qualification receipt and source hashes before generation. Curation yields the release files and a row-level exclusion ledger. It removes whole scenario clusters with an unspecified percent-difference convention or an unestablished protocol condition for comparability. Retained input and target bytes are copied directly from the verified candidate files.

## Provenance and rights

All scenarios, values and language are synthetic and repository-generated. They are scoped to the fictional qualified population modeled by the source constructors. A0.2, A1 and permitted RES-774 material are used only in the overlap audit. The A5 evaluation cohort is separately authored.

The V4 `syn` registry identities describe fictional source-reported readings. Some records have unreported optional protocol metadata. The renderer leaves the field null, and the trusted runtime evaluates applicability using the source record. The deployed route's 1,536-token input and 128-token output bounds constrain which requests are admitted.

The repository license covers source code. A separate dataset license remains an owner decision. Distribution is limited to the approved private destinations and the permitted small samples in Git. Dataset construction authorizes CPU verification only. A3 training and public release require their own gates.

## Evaluation limits

The corpus measures supervision under the assigned synthetic scenario design. Report estimates by scenario cluster because paired and paraphrased examples are dependent. DEV-OOD probes the held-out combinations and wording represented by its manifest. Generalization to questions from real practitioners, populations beyond the source scope, and numerical and final-answer accuracy require separate evidence. The Lean correspondence tests establish alias and operation-field properties for the modeled domain. Scientific gold review separately evaluates whether wording and evidence justify the proposed action.
