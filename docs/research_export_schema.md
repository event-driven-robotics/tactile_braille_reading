# RSNN research export schema v1

User-facing workflow: [research guide](RSNN_RESEARCH_GUIDE.md). Variable semantics: [metrics reference](RSNN_METRICS.md). Schema v1 has been exercised on live and final controlled pilot archives and new GPU benchmark archives. Compatibility with the separate early-stopping adapter remains a coordination task.

## Usage

Keep the active experiment checkout unchanged. Retrieve the monitor alone from a reviewed revision containing the exporter (use a reviewed feature commit if the tools are not in main), and run it using the repository's existing NumPy environment:

```bash
git fetch origin
TOOL_SHA=$(git rev-parse origin/main)
git show "$TOOL_SHA":scripts/monitor_controlled_rsnn.py > /tmp/monitor_controlled_rsnn.py
RUN=results/controlled_rsnn_YOUR_RUN_ID
python /tmp/monitor_controlled_rsnn.py "$RUN" --research-zip "/tmp/rsnn_research_$(date +%Y%m%d_%H%M%S).zip"
```

Replace the example RUN with the actual results directory. This flag does not change the existing watch/CSV/plot interface. Point it at the original controlled grid root, ordinary result directory, or grouped learning-rate HPO result root. Export destination must not already exist or be inside the result root. The command needs NumPy for NPZ histories, but does not import training, torch or NNI. No extra inference. The archive is a best-effort live snapshot, not an atomic transaction spanning all workers. Export IDs must be preserved across snapshots; use the same original experiment root name and scope. The export itself never imports or merges into the early-stopping branch.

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

## Provenance and additive schema-v4 metrics

Actual training entry points now capture Git HEAD, dirty status (including untracked files), GPU model and initial params before training. Each new repetition records split membership fingerprint and available runtime metadata in journals/NPZ, plus timing sidecar. Missing historical metadata stays unknown. Dataset identifier is basename + file size + mtime_ns (stat-v1), NOT a content hash. Split fingerprint hashes sorted train/validation indices in filtered dataset order, class order, sample count and that stat identifier; no raw samples or held-out test membership are exported. The same split calls carry indices without extra RNG draws. Copying/re-encoding a dataset may change its identifier even if membership is equivalent; stronger content-addressed provenance remains a future option. Ordinary runs may seed the RNG once, not independently per repetition; don't invent a repetition seed.

Schema v4 is extended additively: existing fields retain their definitions. Per-class NLL (loss_classification_per_class) is mean score NLL among examples of that class; margin_median_per_class and margin_positive_fraction_per_class are class-specific; margin_p10/p25 use NumPy's default linear percentile of true-class minus strongest competitor score. Prefixes train_online_, train_epoch_, validation_ retain their meanings; missing classes NaN in NPZ/null in JSON. These derive from the same existing detached sample statistics, no new network pass or objective.

Optional --weight-telemetry records 12 scalar fields per epoch, weight_{input,recurrent,output}_{master_relative_l2_change,master_mean_abs_change,effective_changed_fraction,effective_mean_abs_change}. Epoch 1 reference is initialized master and effective weights; later reference is previous epoch end. Relative norm is ||delta||2/||previous||2 (null when denominator zero); absolute means are elementwise; effective comparison uses the actual quantize_weight fixed symmetric grid (no dynamic scale) and representable forward values, not nominal integer codes. This distinction matters at high bit widths. Quantized-only fields are null when unquantized. Disabled by default, including HPO. No extra forward, gradients or random draws; one scalar host transfer per enabled epoch. Persistent state is O(W) master copy, plus O(W) effective copy when quantized (16 W bytes at float64; temporary current/delta arrays add more). For 1,000 weights that is about 16 kB retained, plus temporaries; the first matched six-epoch GPU benchmark verified collection and identical observed learning trajectories, but a precise overhead estimate requires repeated measurements before routine enabling. No stop decision follows from unchanged forward weights.

## Controlled-grid analysis and benchmark consumers

The strict `scripts/analyze_controlled_rsnn.py` consumer validates a controlled expected-accuracy grid archive and emits derived condition, repetition, per-class, paired-contrast and curve CSVs plus summary.json. It requires exact full budgets and necessary metric semantics; `--allow-incomplete` permits exploratory analysis without overall ranking. It is not a generic NNI or ordinary-run analyzer. Keep the original ZIP as canonical evidence. `scripts/run_rsnn_benchmarks.py` uses the exporter for each completed benchmark arm and packages its nested archive in benchmark_report.zip with measured timing and GPU samples; raw logs and test outcomes are excluded. GPU process observations may contain local process names and PIDs. See the [research guide](RSNN_RESEARCH_GUIDE.md) for executable examples and interpretation.

## Deferred instrumentation

Per-sample validation telemetry is implemented as an opt-in companion, not a change to the aggregate ZIP member contract. See [validation-sample companion schema v1](validation_sample_schema.md). The initial consumer requires complete controlled BPTT grids; historical samples cannot be reconstructed, partial sample snapshots are not yet supported, the first real-workstation smoke verified exact learning-metric equivalence and sample coverage, but precise overhead and early-stopping consumer agreement remain open. No test samples.

Sparse BPTT gradient diagnostics are implemented as opt-in additive scalar fields in the existing archive. See [gradient diagnostics](gradient_diagnostics.md) for the exact 28 fields, sampling mask, weighted norms, alignment, residual, missingness and host elapsed timing semantics. The analyzer preserves these in curves.csv and validates sampled coverage for accepted full-budget repetitions. No raw gradient arrays or test outcomes are exported. Initial CPU/GPU verification is tracked separately; no manual e-prop gradient decomposition or active stopping policy is implemented.

### Joint coefficient grids

The optional `--reg-spikes-grid` runner option varies L1 per condition. For these grids `reg_spikes` moves from fixed_parameters to conditions and each epoch's planned factor; actual `reg_spikes_coefficient` and `reg_neurons_coefficient` are independently retained from the journal/NPZ metadata and verified against the plan. Legacy scalar-L1 exports remain valid. The archive members, canonical IDs, objective version and required base schema are unchanged. Strict analysis compares cells by (LR,L1,L2), varies one factor at a time for paired contrasts, and derives total emitted spikes only for explicit full-window BPTT scores. Existing adapters should not group joint grids by LR/L2 alone; consumer validation remains open. No alternative regularizer or checkpoint policy enabled.


### Historical nested-trial log discovery

The [E02 historical alias audit](rsnn_hpo_scope_audit.md) verified exact agreement and mixed-scope rejection but exposed 87 missing log-derived timing estimates in direct-trial export. The targeted R03 fix mirrors original results/<ordinary> and results/<group>/<trial> under logs/, retaining the legacy lookup for nonstandard layouts. No change to canonical scope IDs, schema, provenance meaning or exact-source priority. Local re-audit and CI pending. Missing metadata stays unknown.


The corrected local historical audit verified recovery of all 87 available direct-trial log intervals (three unavailable), zero metric-source differences and zero exact conflicts, with distinct canonical scope IDs and unchanged eligibility. See [R03 verification](rsnn_hpo_scope_audit.md). No schema or provenance reinterpretation; broader R03 remains open.
