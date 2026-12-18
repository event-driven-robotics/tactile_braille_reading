# RSNN research export schema v1 (main-based research integration)

## Usage

Keep the active experiment checkout unchanged. Retrieve the monitor alone from the diagnostics branch, and run it using the repository's existing NumPy environment:

```bash
git fetch origin
git show "$TOOL_SHA":scripts/monitor_controlled_rsnn.py > /tmp/monitor_controlled_rsnn.py # reviewed tool revision
RUN=results/controlled_rsnn_20261210_112212_827979_545064
python /tmp/monitor_controlled_rsnn.py "$RUN" --research-zip "/tmp/rsnn_research_$(date +%Y%m%d_%H%M%S).zip"
```

This new flag does not change the existing watch/CSV/plot interface. Point it at the original controlled grid root, ordinary result directory, or grouped learning-rate HPO result root. Export destination must not already exist or be inside the result root. The command needs NumPy for NPZ histories, but does not import training, torch or NNI. No extra inference. The archive is a best-effort live snapshot, not an atomic transaction spanning all workers. Export IDs must be preserved across snapshots; use the same original experiment root name and scope. No automatic import/merge into the early-stopping branch has been performed.

## Members

| Member | Structure |
|---|---|
| manifest.json | export_schema_version=1, experiment_id, kind, UTC exported_at, observed counts, identity notes, SHA-256 of every other member |
| experiment_plan.json | Controlled plan subset (fixed parameters, seeds, split seed, budget, scheduler and measured grid timing); empty for generic folders |
| conditions.json | Array of condition/trial rows, status, parameters, planned/observed counts, completed full-budget seeds, available worker timing |
| repetitions.json | Array of observed repetitions, identity, seed, planned/observed epoch count, full-budget and exact-full-budget flags, status, provenance, timing and missing metrics |
| epochs.jsonl | One JSON record per observed epoch; no test metrics or raw arrays |
| issues.json | Array of read/identity/conflict warnings |

Illustrative epoch record (abbreviated; values illustrative, not experiment results):

```json
{"experiment_id":"controlled_example","trial_id":"fixed_001","repetition":1,"seed":42,"epoch":1,"repetition_id":"[\"controlled_example\",\"fixed_001\",1]","epoch_id":"[\"controlled_example\",\"fixed_001\",1,1]","source":"journal","acc_validation":0.4,"validation_margin_mean":0.5,"timing_epoch_seconds":80.0,"timing_source":"measured_epoch","metric_sources":{"acc_validation":"journal","validation_margin_mean":"journal","timing_epoch_seconds":"journal"}}
```

Identity is the canonical JSON tuple [original experiment root name, trial ID, one-based repetition number, one-based epoch]; the repetition identity omits epoch. Seed is separate metadata and checked where known. Export timestamps do not enter identity. Do not mix direct trial-folder and grouped HPO-root exports as independent datasets. If moving or renaming historical folders, preserve the original identity/scope; arbitrary relocated trees are not automatically reconciled. Use epoch_id to deduplicate across snapshots, preferring exact fields over rounded ones. The reader reports conflicts within a snapshot; cross-ZIP reconciliation is the consumer's responsibility. The adapter should refuse conflicting exact records rather than selecting whichever ZIP is newest.

- source: npz, journal, or log_rounded. metric_sources gives provenance for individual merged measurements. Null/absent means unavailable, not zero. A rounded log value is never an exact substitute.
- exact_full_budget means contiguous epochs 1..planned budget with exact validation accuracy and no detected conflicting exact records; it does NOT guarantee all optional diagnostics are present or final artifact processing succeeded. Check missing_metrics and per-field values before replay. A repetition can be complete while its condition is still running.
- NPZ takes precedence for conflicting values, but exact_conflict is set and issues contains a warning; such a repetition is ineligible for exact full-budget comparisons. Duplicate exact records are flagged. An incomplete trailing JSONL line is ignored during live reads; corrupt complete files are reported and omitted.
- Explicit metric and provenance allowlists exclude test scores, losses, predictions, raw data, and heavyweight traces. Ambiguous historical acc_test is not reinterpreted as validation. Historical NPZ-only histories with explicit acc_validation are supported. Missing historical fields are not reconstructed.
- Generic ordinary/HPO discovery uses existing results folders, optional hpo_summary.json seed list and parameters, journals, NPZs and recognizable logs. A final summary is not authoritative NNI manager status; status may remain UNKNOWN. Direct NNI SQLite/remote-manager ingestion is not implemented here. No historical run revision or GPU model is inferred from exporter revision or current workstation.

## Timing semantics

All new durations use monotonic perf_counter/monotonic clocks and are elapsed host wall time, not synchronized GPU kernel timings. No CUDA synchronization was added for timing. Existing GPU operations may naturally synchronize.

| Field | Boundary |
|---|---|
| timing_epoch_seconds | Beginning of epoch loop body through optimization, online metrics aggregation, optional fixed-weight train evaluation, validation evaluation and selected-checkpoint copying; ends before appending timing fields, writing epoch journal, NNI callback, progress-bar description and epoch-complete logging |
| timing_optimization_seconds | Immediately before batch iterator creation/iteration through final optimization batch and loop exit; includes loading, transfers, existing synchronizations, backward, optimizer, batch logging; excludes subsequent epoch-level aggregation |
| timing_batch_mean_seconds / timing_batch_median_seconds | Intervals from pre-iterator start or preceding batch end to current batch log completion; first batch includes loader startup |
| timing_batch_count | Number of completed optimization batches |
| timing_train_evaluation_seconds | Optional fixed-weight training evaluation, including its RNG isolation; 0 when skipped |
| timing_validation_seconds | Validation evaluation and metric-history append; 0 without validation |
| repetition_timing_NNN.json duration_seconds | Repetition entry through finalization before atomic sidecar write and completion log; excludes post-loop aggregate plotting/artifact work |
| setup_seconds | Repetition entry through loading/preprocessing/setup before training branch |
| training_call_seconds | Includes journal setup, build_and_train, epoch loop, callbacks/logging and return bookkeeping; not just summed epoch core durations |
| selected_model_evaluation_seconds | Aggregate elapsed selected-checkpoint train/validation/final test evaluation; contains no test outcome |
| finalization_seconds | Post-evaluation result bookkeeping, callbacks, per-repetition artifact persistence and cleanup to sidecar boundary |
| measured_epoch_core_seconds | Sum of measured epoch durations only when every observed epoch has such timing; not actual parallel makespan |

Epoch 1 has measured timing in schema-v4 runs. Older logs can estimate intervals between consecutive completed epochs within a repetition, not epoch 1. timing_source/timing_sources distinguish measured_epoch, log_interval, unavailable. Repetition and worker durations have separate measured_repetition / measured_worker labels; grid wall time is measured_grid. Condition timing includes scheduler polling granularity; no attempt to infer isolated GPU runtime. A null value in NPZ cannot erase a usable prior timing estimate or relabel it as measured. Batch and epoch rates summarize recent measurements; they are not a guarantee of future throughput.

## Current producer v5 and historical provenance

Archive version 1 is independent of epoch metrics schema v5 and sample
companion v2. Current main records the encoded-file SHA256 dataset identity,
preprocessing identifier, ordered-source-membership-v2 split fingerprint,
realized dtype, RNG policy, connectivity, classification window and numerical
integrity policy where available. See the [data and model conventions](rsnn_model_conventions.md)
and [metrics reference](RSNN_METRICS.md). No held-out membership, test metrics
or raw traces are included. Historical stat-v1 and filtered-membership-v1
identifiers stay historical; missing fields remain unknown. Do not equate
old and corrected inputs, or infer provenance from exporter revision.

Current loss_train is sample-weighted mean of actual native batch objectives;
weighted components use the same sample weights. Historical v4
mean-of-batch-means is distinct. The v5 FP32 archive consistency check bounds
roundoff from the two native additions (gamma_2 for nonnegative terms);
historical checks and exact scientific acceptance are unchanged.
Per-class NLL/margin, lower-tail percentiles and optional weight telemetry
retain their documented meanings. Weight telemetry v3 additionally distinguishes
topology-eligible recurrent connections; do not mix definitions.

Failure markers take precedence over earlier valid epochs, including exact
full-budget histories. Failed repetitions are excluded from paired/strict
exploratory comparisons; exact_full_budget describes coverage only.
Historical direct versus nested trial logs are resolved without changing
snapshot identities. NNI manager status is not inferred from local summaries.

## Optional research instrumentation

Gradient telemetry (default off) adds 28 explicitly allowlisted scalar fields
to sampled BPTT histories, including measurement time, sample mask, norms,
cosines and residuals. Missing is not zero. See [gradient diagnostics](gradient_diagnostics.md).
The aggregate ZIP retains its existing members and schema v1. The separate
[validation companion](validation_sample_schema.md) v2 binds actual ordered
source rows and dataset/preprocessing/split to the aggregate hash. Historical
v1 remains supported. Local sample capture supports both score kinds; portable
offline sample analysis is BPTT-only. No test samples. Full-trial emitted spikes
require explicit full-window BPTT metadata.

The controlled runner supports optional joint L1/L2/LR factors, with original
scalar L1 behavior by default. Offline analyzer and benchmark tools are
described in the [research guide](RSNN_RESEARCH_GUIDE.md). No live stopping
policy, HPO search-space changes or new experiment approval follows.
