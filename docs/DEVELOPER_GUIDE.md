# Developer Guide

This guide captures operational details for contributors maintaining and extending the RSNN training pipeline.

## Primary Entry Points

- Training script: `scripts/braille_reading_rsnn.py`
- Core model/runtime logic:
  - `utils/neuron_models.py`
  - `utils/snn.py`
  - `utils/train_snn.py`
  - `utils/validate_snn.py`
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
- without `--validation`, test also selects the epoch, so the resulting score
  is a selection-holdout estimate rather than an unbiased test
- `--early_stop_epochs`, `--early_stop_threshold` adaptive early-stop controls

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
- `--mechanoreceptor_encoding`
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
