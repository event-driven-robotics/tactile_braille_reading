# Developer Guide

This guide captures operational details for contributors maintaining and extending the RSNN training pipeline. For user-facing commands and interpretation see the [research guide](RSNN_RESEARCH_GUIDE.md), [metrics reference](RSNN_METRICS.md) and [export contract](research_export_schema.md).

## Primary Entry Points

- Training script: `scripts/braille_reading_rsnn.py`
- Core model/runtime logic:
  - `utils/neuron_models.py`
  - `utils/snn.py`
  - `utils/train_snn.py`
  - `utils/validate_snn.py`
  - `utils/classification_metrics.py` (shared detached metrics and epoch journal)
  - `utils/weight_telemetry.py` (optional master/effective weight deltas)
  - `utils/research_provenance.py` (runtime identity and repetition timing)
- Research tools:
  - `scripts/run_controlled_rsnn_experiment.py`
  - `scripts/monitor_controlled_rsnn.py`
  - `scripts/analyze_controlled_rsnn.py`
  - `scripts/plan_rsnn_benchmarks.py` / `scripts/run_rsnn_benchmarks.py`
- Tests:
  - `scripts/tests/test_neuron_computation.py`
  - `scripts/tests/test_parser_logic.py`
  - `scripts/tests/test_network_creation.py`

## Environment and Dependencies

Install project dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install pytest
```

## Training and Evaluation Workflow

Default training:

```bash
python scripts/braille_reading_rsnn.py
```

Common quick run:

```bash
python scripts/braille_reading_rsnn.py --letters A B --epochs 10 --nb_hidden 50
```

Resume training from latest checkpoint in a run folder:

```bash
python scripts/braille_reading_rsnn.py --resume-run-id <run_id>
```

Inference-only evaluation from a resumed run:

```bash
python scripts/braille_reading_rsnn.py --resume-run-id <run_id> --inference-only
```

## Key CLI Parameters

Learning mode:
- `--eprop` (otherwise BPTT)
- `--eprop_mode {frenkel,bellec}`
- Legacy aliases still accepted: `experimental`, `traditional`

Evaluation/stop behavior:
- `--validation` selects models on validation and evaluates the selected model
  on test; test is not evaluated during training
- without `--validation`, retain the final completed epoch; training accuracy
  selects artifacts across repetitions. Test never selects checkpoints or repetitions.
- `--evaluation-metric {legacy_accuracy,expected_accuracy}`: expected mode requires
  validation; internal expected evaluation omits discrete tie draws and isolates
  PyTorch CPU/selected-device RNG. Legacy selection preserves discrete semantics.
- `--random_tie_breaking` controls discrete tie draws only, not uniform expected correctness.
- `--train-eval-interval N`: default 5 ordinary/controlled, 0 learning-rate/encoding HPO.
  Schema-v4 `acc_train` is always online expected accuracy; the fixed-weight
  history is separate and masked when skipped. Fixed train evaluation isolates RNG.
- `--early_stop_epochs`, `--early_stop_threshold`: legacy rule requires interval 1;
  expected-accuracy training rejects it. New stopping policies are a separate workstream.
- `--weight-telemetry`: optional detached per-matrix epoch changes, disabled by default.

Artifact policy:
- `--save_artifacts_for {all,best,none}`
  - `all`: save per-repetition model/traces
  - `best`: save only globally best repetition model/traces
  - `none`: skip model/traces (metrics still saved)

Trainability controls:
- `--train_rec_ff`
- `--train_rec_rec`
- `--train_out_ff`

Resume/inference:
- `--resume-run-id`
- `--resume-model-name`
- `--inference-only`
- Alias forms also accepted:
  - `--resume-training`, `--resume_training`
  - `--inference_only`

Input/encoding controls:
- `--encoding_type {mechanoreceptor,sigma-delta}`
- `--threshold`
- `--time_bin_size`
- `--selected_channels`

## Output Layout

Each run creates independent artifact folders. Automatic run IDs use
`YYYYMMDD_HHMMSS_ffffff_PID` (microseconds and process ID) via the shared
`utils.run_ids.create_run_directories` helper. It creates parent folders safely
when processes start concurrently and rejects an existing automatic results
folder. Explicit NNI trial IDs and existing resume IDs are unchanged.
- `results/<run_id>/`
- `models/<run_id>/`
- `figures/<run_id>/`
- `logs/<run_id>/`

Important artifacts:
- Per-repetition metrics:
  - `results/<run_id>/braille_reading_rsnn_*_rep_*.npz`
  - `results/<run_id>/epoch_metrics_rep_NNN.jsonl` (flushed strict JSON, one record per epoch)
  - `results/<run_id>/repetition_timing_NNN.json` (atomic monotonic timing sidecar)
- Trace artifacts (when enabled):
  - `results/<run_id>/best_model_traces_*_rep_*.npz`
  - Includes `record_mode` metadata and train/test spike traces.

## Testing

Run full test suite:

```bash
python -m pytest scripts/tests -ra -vv
```

Run smoke subset only:

```bash
python -m pytest scripts/tests -m smoke -q
```

## CI Health Check

Workflow: `.github/workflows/health-check.yml`

The full CPU suite runs once on Python 3.11 (the declared minimum Python
version), on pull requests and pushes to main. It includes all smoke tests;
use the smoke marker locally for quick checks. NNI reporting tests inject a
mock reporter, so no NNI installation, service, dataset or GPU is required.
Integration tests use small deterministic synthetic datasets to exercise real
optimizer updates, checkpoint saving/loading, quantized forward and export paths,
stratified splitting and validation-only model selection. Use branch protection
on the full job if desired.


### Training hyperparameter HPO

The launcher `scripts/nni_training_param_optimization.py` and trial module
`utils/nni_training_param_optimization_backbone.py` reuse the existing
`run_training` pipeline. An explicit split seed controls stratified sample
membership; separate repetition seeds reset training randomness before each
repetition. Controlled HPO calls require validation, fail on incomplete
repetitions and detect non-finite loss, gradient and weights. The legacy
encoding HPO scalar (maximum validation over repetitions) is unchanged;
the new trial aggregates the completed repetition callback metrics using
their mean validation selection accuracy. Test diagnostics are local only.
The optional NNI service is mocked in unit tests; verify actual scheduling
and manager compatibility on the workstation with `--quick`.


## Research instrumentation invariants

- BPTT uses mean hidden counts over the actual batch before squaring for normalized L2. Classification, weighted L1/L2 and raw regularizer statistics remain distinct; e-prop's manual updates are unchanged. Never change optimization as a side effect of logging or evaluation.
- Both learning algorithms use the configured classification window for scores; hidden statistics use the full sequence. Detached shared diagnostics reuse existing forward passes. Per-class metrics follow class_labels; absent classes and skipped/non-applicable metrics are missing (NaN/null), not zero. Nonfinite computed metrics fail strict evaluation.
- Expected accuracy is 1/k for a correct class among k exact maximum ties; it must not depend on sampled predictions for fixed scores. Expected-mode evaluation defers any requested prediction sampling until after forwards, and restores PyTorch RNG. Fixed-weight train evaluation must not change subsequent training randomness.
- Preserve training/validation/test isolation. Validation controls checkpoint/HPO selection; ties among equal validation maxima select the last epoch. No validation means final epoch. Epoch journals and research export allowlists exclude test metrics, labels, raw arrays and traces. Local selected-model artifacts may contain test outcomes, never use them for tuning.
- Schema-v4 histories align every measured or missing diagnostic to its epoch; journal writers refuse to append to previous files. Keep versioned semantics (including aggregation, score type and loss objective) explicit. Export consumers must validate checksums, identities, metric source, coverage and exact conflicts. Never promote rounded logs to exact records, reconstruct missing old fields or infer historical revision/hardware from exporter revision.
- Runtime metadata describes the training checkout and actual split; dataset stat identity is not a content hash. Preserve split membership and class order without extra random draws. Benchmark orchestration hashes the input file independently.
- Weight telemetry uses actual forward quantized values from the shared quantizer, not nominal integer codes, with no writes to weights or gradients. Missing effective metrics for unquantized runs remain missing. Sparse BPTT gradient decomposition is optional and uses autograd.grad on the existing graph before unchanged total-loss backward. Never replace .grad with the component sum; preserve optimizer/RNG and trainable/frozen distinctions. See [gradient diagnostics](gradient_diagnostics.md) for verification and costs. Opt-in validation sample persistence reuses the existing detached collector, preserving full score vectors and validation IDs only. See [companion contract](validation_sample_schema.md); never change the aggregate archive member set or capture test samples.
- Timing uses monotonic elapsed host time without adding CUDA synchronization. Distinguish epoch core, optimization, evaluation, repetition, worker and grid wall time. Log intervals are estimates. More concurrent workers do not necessarily improve throughput.
- Never alter an executing checkout, including queued jobs; use an isolated pinned worktree. Benchmarks preview by default, require explicit execution, verify completed pilot and clean revision, fail on bad arms and preserve partial results. The legacy schema-v3 preflight accepts missing scheduler timing only when ranking, exact coverage and recomputed objectives prove completion.

### Relevant regression tests

Run `python -m pytest scripts/tests -q` for the CPU health check. Targeted controlled-grid, archive-analysis and orchestration tests:

```bash
python -m pytest scripts/tests/test_controlled_rsnn_experiment.py \
    scripts/tests/test_analyze_controlled_rsnn.py \
    scripts/tests/test_run_rsnn_benchmarks.py -q
```

The tests cover synthetic plans, safe scheduler capacity/failure, export/analyzer checks, preview and legacy-pilot guards, sequential arms and partial reports. The full suite also covers metrics, normalized losses, quantization and seeded evaluation/telemetry behavior. CPU CI and mocked orchestration are not hardware benchmark evidence. For an actual GPU regression use the research guide's matched cadence/telemetry pilot and inspect exact histories, split/revision identity and measured timing. Record the evidence in the progress tracker; do not make a new speedup claim from one timing round.
