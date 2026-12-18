# Validation sample companion schema

## Current producer: version 2

The opt-in `--validation-samples` flag records **validation selection only** in
expected-accuracy training. It is off by default and rejects inference-only,
legacy accuracy, or missing validation. The normal evaluation, selection,
optimizer and RNG policies are unchanged. Each row is captured from the same
forward as its aggregate epoch metrics; no additional evaluation is made.
The accepted aggregate matrix is kept unchanged; score tensors are captured
separately. Actual encoded source-row IDs travel with the validation batches,
and exact ordered coverage is required (including same-class permutations).

One exclusive `validation_samples_rep_NNN.jsonl` file per repetition. One
contiguous JSON object per epoch, 1-based epoch and repetition. No test
examples, raw tactile signals, extended trajectories or predictions are written.

Fields: `sample_schema_version=2`, `sample_id_kind="encoded_source_row"`,
`split="validation"`, `dataset_identifier` (sha256 of encoded file),
`preprocessing_identifier`, `split_fingerprint` (ordered-source-membership-v2),
`classification_window_steps` (0 means full trial), `class_labels`,
`repetition`, `seed`, `repository_commit`, `score_type`, `sample_ids`,
`targets`, `epoch`, `scores`, `expected_correctness`, `margin`, `nll`,
`hidden_spikes_mean`. All sample lists align in canonical validation order;
scores have shape [sample,class], other statistic arrays shape [sample].
Identity is the dataset + preprocessing + split + encoded row. Encoded rows
are not raw acquisition IDs. No conversion of historical filtered indices.

BPTT scores are output spike counts in the realized classification window;
e-prop scores are sums of membrane probabilities. Both may be captured; the
offline companion exporter/analyzer deliberately supports **BPTT counts only**.
Never treat probabilities as emitted spikes. Full-trial output and total
emitted spikes require an explicit full-window BPTT score contract.
Expected correctness allocates uniform mass among exact maxima; margins and
score NLL come from the same accepted collector. Hidden spikes mean is over
hidden neurons and counts the entire trial.

## Portable companion

`scripts/analyze_validation_samples.py export RUN AGGREGATE.zip --output COMPANION.zip`
requires a complete controlled, exact, validation-only BPTT export. It verifies
checksums, identity, coverage, score and class statistics, aggregate agreement
and ordered membership. Archive version 2 contains manifest.json and
validation_samples.jsonl; the manifest binds the aggregate archive hash and
sample payload hash. Mixed v1/v2 records are rejected. The aggregate research
ZIP remains version 1; current epoch metrics are version 5.

`scripts/analyze_validation_samples.py analyze AGGREGATE.zip COMPANION.zip --output DIRECTORY`
writes selected/final, persistence, across-seed, fractional confusion and
available spike summaries. Version 2 grouping includes dataset, preprocessing
and split identity. No training or test selection. Output must be outside
source experiment for export, and must not already exist. The original
historical campaign and companion reproducibility tools retain their original
source pins and input semantics; new v2 is not evidence about the old campaign.

## Historical version 1 (read-only)

The historical reader remains supported and the v1 meanings, source identities,
checksums and analysis output are retained. The old schema used filtered dataset
indices scoped by the split fingerprint and did not declare preprocessing or
classification window in its sample records. It is not safe to join v1 and v2
IDs or reinterpret v1 as corrected encoded rows. Original specification at
[research source 19981c3](https://github.com/event-driven-robotics/tactile_braille_reading/blob/19981c385272f195758cd03a7fcde4805242720d/docs/validation_sample_schema.md).
