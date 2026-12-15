# Validation-sample companion schema v1

Status: opt-in implementation on the research follow-up branch; CPU regression and first matched real-GPU smoke verified. All 720 observations were valid, and aggregate learning histories matched exactly. The companion was 15,956 bytes compressed (61,303 bytes uncompressed JSONL); measured validation time increased by 0.19 s/epoch in one sequential pair. Precise causal overhead and peak memory are not established. See the [research progress tracker](rsnn_research_followup_plan.md) for detailed evidence. Consumer agreement with the separate early-stopping workstream remains open. This contract does **not** change the six members, version or required fields of the [aggregate research ZIP](research_export_schema.md). The aggregate archive adds only optional validation_samples provenance. Do not mix the companion data into the older adapter without explicit version/consumer validation.

## Scope and identity

Use `--validation-samples` for ordinary or controlled expected-accuracy training with a validation split. Default off. The learning-rate HPO backend accepts the programmatic override, but the HPO launcher does not expose a flag and no HPO default changes. Inference-only/legacy-accuracy capture is rejected. Capture happens only in the existing epoch-end validation pass, never online training, fixed-weight train evaluation, final selected-model evaluation or held-out test. The controlled runner is BPTT; the shared writer can also record e-prop scores, but the first companion exporter/analyzer deliberately supports **complete controlled BPTT grids only**.

The existing split carries filtered dataset indices through its stratified split calls. When enabled the loader retains the validation IDs on the validation dataset, in its exact DataLoader order (shuffle=False). The writer checks sample count and target ordering. It never writes raw sensor data, train/test IDs or test scores. Sample identity is (split_fingerprint, sample_id), not an ordinal within an epoch or an original unfiltered trial identifier. The fingerprint includes the stat-based dataset identifier and train/validation membership; it is not content-addressed. Compare only within the same split fingerprint and class order. Dataset files must remain unchanged across runs. Copying/re-encoding can change the fingerprint. No cross-split sample matching is supported. Filtered indices and validation labels may still be sensitive metadata; review before sharing externally.

## Local journal

Each enabled repetition writes `validation_samples_rep_NNN.jsonl` beside its usual aggregate history. One strict JSON record per epoch, newline-terminated and flushed (not fsynced). Exclusive creation prevents accidental append to an older run. A failure during writing fails the training repetition rather than silently ignoring missing records. The journal and aggregate journal are not a transactional pair; interruption may leave one ahead of the other. The initial companion exporter requires a final, complete controlled archive and all sample epochs; it does not try to repair or export partial sample snapshots. Ordinary-run local sample journals are readable using the documented schema, but not accepted by the strict controlled companion tool.

| Field | Meaning |
|---|---|
| sample_schema_version | 1 |
| split | validation |
| split_fingerprint, dataset_identifier | Existing runtime identity; dataset_identifier is stat-v1, not a byte hash |
| class_labels | Ordered output labels |
| repetition, seed, epoch | One-based repetition and epoch, actual repetition seed when known (null otherwise) |
| repository_commit | Executing training revision, nullable |
| score_type | output_spike_count (BPTT) or summed_membrane_softmax (e-prop) |
| sample_ids | Filtered dataset indices in evaluation order, unique per epoch |
| targets | Zero-based true class indices, aligned with IDs |
| scores | N x C actual classification scores using the configured window, float64 storage preserves the values from the original dtype |
| expected_correctness | N values: 1/k if true class among k exact maximum ties, else 0 |
| margin | N true-class scores minus maximum wrong-class score, computed with training dtype |
| nll | N negative log softmax true-class scores, computed with training dtype |
| hidden_spikes_mean | N full-sequence hidden spikes averaged over hidden neurons |

All numeric fields must be finite. Record sample vectors share one order and length. Score rows retain **all** class values, not sampled predictions. This allows reconstruction of maximum tie sets, strongest competitors and fractional expected confusion. No additional forward pass, no random tie draw, no modification to scores, weights, gradients, losses or selection. Existing detached aggregate collector appends the scores to its epoch tensor only when enabled and transfers the combined statistics once. Additional retained score storage is O(N*C); JSON serialization and disk I/O are additional costs and occur within measured validation/epoch time. A six-class pilot with 120 validation samples x 810 epochs has 97,200 sample observations; float64 score values alone would be about 4.7 MB binary, plus metadata/statistics. JSON size depends on score precision and values; ZIP compresses repetitions. Measure actual overhead/size before enabling at large HPO scale.

## Portable companion export and offline analysis

Use the usual final aggregate export first. From a reviewed checkout, with RUN set to the absolute completed controlled result directory and a fresh output location:

```bash
RESEARCH="/tmp/rsnn_research_$(date +%Y%m%d_%H%M%S).zip"
SAMPLES="/tmp/rsnn_samples_$(date +%Y%m%d_%H%M%S).zip"
ANALYSIS="/tmp/rsnn_sample_analysis_$(date +%Y%m%d_%H%M%S)"
python scripts/monitor_controlled_rsnn.py "$RUN" --research-zip "$RESEARCH"
python scripts/analyze_validation_samples.py export "$RUN" "$RESEARCH" --output "$SAMPLES"
python scripts/analyze_validation_samples.py analyze "$RESEARCH" "$SAMPLES" --output "$ANALYSIS"
```

All commands are read-only with respect to the source directory. Use a new output ZIP/directory. The two-member companion ZIP contains manifest.json and validation_samples.jsonl. Manifest records sample_export_schema_version=1, experiment_id, exact aggregate_archive_sha256 (of the original ZIP bytes), observed epoch/sample counts and SHA-256 of validation_samples.jsonl. Each sample record extends the local record with experiment_id, trial_id, repetition_id and epoch_id, using the existing canonical aggregate epoch IDs. Export refuses unmatched/duplicate epochs, missing or unexpected fields, incomplete records, identity/class-order/split/label mismatches, bad counts and nonfinite values. It checks reconstructed expected correctness and margins against score vectors, NLL against stable score softmax (tolerance for original low-precision arithmetic), and exact aggregate validation accuracy, class counts, per-class accuracy, mean margin, tie/silence fraction, NLL and hidden activity. The analyzer repeats integrity checks before generating output. It does not verify original data bytes or reconstruct membership from raw data; metadata identity is scoped to the existing loader fingerprint. A new copy of the aggregate ZIP with different bytes requires a new companion export.

Send both original ZIPs together. The original aggregate archive is canonical for checkpoint selection; no new stop criterion is calculated from sample data. Offline analysis requires NumPy, not PyTorch/CUDA/NNI. Outputs:

| Output | Purpose |
|---|---|
| sample_persistence.csv | Per repetition/sample: mean expected correctness across all epochs, fraction of zero or unique-correct epochs, first unique-correct epoch, final correctness and margin range |
| sample_selected_final.csv | Per repetition/sample at selected and final epochs, expected correctness, NLL, margin, activity, scores, exact maximum tie classes |
| expected_confusion.csv | Per repetition/phase/true/predicted class: expected count and row-normalized fraction (null when class absent) |
| sample_across_seeds.csv | Per condition/split/sample/phase: seed count, mean expected correctness, number of seeds with zero or unique-correct result, mean/min margin and mean NLL |
| sample_spike_summary.csv | Full-window BPTT only: selected/final hidden, output and total spike means, total p50/p90/p95, by class and expected-correctness category |
| summary.json | Coverage, checksums and interpretation limitations |

Expected confusion assigns 1/k of a sample to each of k maximum-score classes, including incorrect-only ties and all-zero scores. Rows sum to class count before normalization; diagonal expected fractions reproduce per-class expected accuracy. It is not a discrete sampled confusion matrix. A sample with repeated negative margins and zero expected correctness across seeds deserves investigation, but repeated epoch observations of the same sample are not independent statistical replicates. Use validation diagnostics to guide follow-up research, not to infer unbiased test performance.

## Early-stopping adapter handover

Keep using the aggregate schema-v1 ZIP unchanged. The companion is optional, linked by epoch_id and exact aggregate ZIP hash, with split-scoped sample IDs. The initial scope is complete controlled runs, no live sample replay. Existing aggregate-only replay should not require any companion data. Future agreement is needed on partial snapshots, identity across exports/splits, coverage and exact conflict rules, storage/overhead and whether any sample signal is useful for stopping. Do not add a sample-dependent stop rule until validated separately on full histories. No held-out test outcomes or test sample identities are included.


## Current consumer acceptance work

See [E04/E05 local boundary/reproduction audit](rsnn_companion_reproducibility.md) and [E07 handover proposal](rsnn_early_stopping_research_handover.md). Aggregate-only consumer acceptance verified under E01/E02; explicit companion contract review pending. Original ZIPs remain local; share compact derived evidence only. Operator confirms class indexing and identity correct; historical defect concerns missing input channels, not class remapping.


E04 technical boundary audit verified locally: four complete linked archive pairs and all 1,339,200 sample observations validated, companion-as-aggregate and wrong-pair rejections passed. See [verified evidence](rsnn_companion_reproducibility.md). Explicit ES contract acceptance remains open.
