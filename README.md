# Braille Letter Reading with RSNNs

## RSNN scientific reference and research status

On `research/rsnn-performance`, P3 scientific corrections are complete (33/33 decisions accepted, 1,636 regression tests passed at `e49821c`). P4 is closed and R1 is approved and frozen at `e49821c` (1,636 tests, 28 exact W1 and 32 exact W2 comparisons). P5.0, P5a, P5b and P5c are accepted within documented scope. P5c is retained as a code simplification; P5d is accepted for the measured local hidden-layer memory reduction after 1833/1833 final regression tests; original whole-training NO_CLEAR_BENEFIT and unverified CPU timing non-regression caveats remain. P5e.1 is accepted as verified redundant computation elimination (1883/1883 full tests), without a measured timing or memory benefit claim. P5e.2 is accepted after exact clean two-batch replay, 19.28% clean allocated-peak reduction for the tested two-copy Frenkel workload, and 1935/1935 regression tests. P5 formally closed and accepted 2026-12-17: 72 exact pairs, verified 1935-test evidence, CUDA BPTT runtime reductions 8.395%/6.997%, and 21.136% two-copy CUDA peak allocated reduction for both e-prop modes. Other timing/memory caveats remain. R1 unchanged; accepted P5 production bf71ca9. No further P5 experiments or P6 implementation authorized.

N1 naming and readability changes at `802c237` are accepted (2026-12-17): 36/36 exact CPU/CUDA pairs against P5, 1,935/1,935 fresh regression tests. See [N1 closure and evidence](docs/rsnn_n1_closure.md). Use the [current code naming reference](docs/rsnn_code_naming_reference.md) for the renamed `grads_batch` arguments and forward, neuron, metric and data locals. Historical protocols retain their original revision-specific names and source anchors.

| Read this for… | Documentation |
|---|---|
| What changed, why, validation and evidence | [P3 closure and evidence index](docs/rsnn_performance_p3_closure.md) |
| LIF equations, optional autapses and e-prop | [RSNN model conventions](docs/rsnn_model_conventions.md) |
| Supported features, equivalence and benchmark methodology | [P4 reference specification](docs/rsnn_performance_p4_reference.md) |
| Accepted R1 performance baseline and immutable source registry | [P4 results](docs/rsnn_performance_p4_results.md) |
| Optimization candidates and accepted memory attribution | [P5 plan](docs/rsnn_performance_p5_plan.md) · [P5.0 results](docs/rsnn_performance_p5_memory_protocol.md) · [P5a protocol](docs/rsnn_performance_p5a_protocol.md) · [P5a/P5b evidence](docs/rsnn_performance_p5ab_evidence_audit.md) · [P5c protocol](docs/rsnn_performance_p5c_protocol.md) · [P5d protocol](docs/rsnn_performance_p5d_protocol.md) · [P5e.1 closure](docs/rsnn_performance_p5e1_protocol.md) · [P5e.2 protocol](docs/rsnn_performance_p5e2_protocol.md) |
| Cumulative P5 closure and evidence register | [P5 closure](docs/rsnn_performance_p5_closure.md) · [next work packages](docs/rsnn_post_p5_work_packages.md) |
| Current identifiers, tensor axes and API migration | [N1 code naming reference](docs/rsnn_code_naming_reference.md) · [Naming inventory](docs/rsnn_n1a_semantic_naming_audit.md) · [Final validation](docs/rsnn_n1_validation_protocol.md) |
| Future current-state-only / online e-prop research | [Streaming e-prop proposal](docs/rsnn_streaming_eprop_research.md) |
| Reproduce the initial local reference pilot (W0–W2) | [Resource-efficient execution protocol](docs/rsnn_performance_p4_execution.md) |
| Implementation and operational guidance | [Developer guide](docs/DEVELOPER_GUIDE.md) |
| Full decision history and project gates | [Correction register](docs/rsnn_performance_p3_correction_register.md) · [Research roadmap](docs/rsnn_performance_plan.md) |

Raw validation evidence remains in the local results hierarchy; Git records checksums, scripts and scientific assessments. Historical runs are not silently reinterpreted under the corrected contracts.

You can find the Frontiers publication "Braille letter reading: A benchmark for spatio-temporal pattern recognition on neuromorphic hardware" [here](https://www.frontiersin.org/articles/10.3389/fnins.2022.951164/full).

Primary entry point:

```bash
python scripts/braille_reading_rsnn.py
```

Original publication:
- Frontiers article: https://www.frontiersin.org/articles/10.3389/fnins.2022.951164/full

Additional maintainer notes:
- [docs/DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md)

## Research follow-up integration

The main-based research follow-up was scientifically accepted on 2026-12-18 (64/64 exact CPU/CUDA pairs; 2051/2051 regression tests including all 1935 baseline identities). See the [closure and evidence register](docs/rsnn_research_integration_closure.md). PR #16 remains subject to explicit merge authorization; no new experiments are authorized. See the [living
integration tracker](docs/rsnn_research_integration_plan.md), [metrics reference
(v5)](docs/RSNN_METRICS.md), [research workflow](docs/RSNN_RESEARCH_GUIDE.md),
[gradient diagnostics](docs/gradient_diagnostics.md), and [sample schema
(v2)](docs/validation_sample_schema.md). The accepted P3/P5/N1 scientific core
and CI01 PyTorch 2.13.0 clamp convention are retained; CI02 remains separate.
Historical research results retain their original source/input identities
and are not corrected-input evidence. New experiments require their own
approval; integration is not acceptance of a new campaign.

## Braille Context

Braille is a tactile writing system based on dot-cell patterns. This project
uses event-based tactile sensor recordings to classify temporal braille patterns
with spiking neural networks.

## Data

Dataset records:
- Original dataset: [10.5281/zenodo.7050094](https://zenodo.org/records/7050094)
- Source dataset: [10.5281/zenodo.13841759](https://zenodo.org/records/13841759)

The training script expects encoded data under `./data/100Hz/` by default:
- `mechanoreceptor_encoded.pkl` for `--encoding_type mechanoreceptor`
- `data_braille_letters_100Hz_th<threshold>.pkl` for `--encoding_type sigma-delta`

Examples of sigma-delta files are:
- `data_braille_letters_100Hz_th1.pkl`
- `data_braille_letters_100Hz_th2.pkl`
- `data_braille_letters_100Hz_th5.pkl`
- `data_braille_letters_100Hz_th10.pkl`

Use `--input_data_path` if your data lives somewhere else. The path should end
with a trailing slash, for example `--input_data_path ./data/100Hz/`.

## Encoding Generation

Use `scripts/event_transform.py` to generate encoded datasets from raw tactile
trials before training or standalone analysis.

Supported encoding modes:
- `mechanoreceptor`: FA-I and SA-II spike streams.
- `sigma_delta`: ON and OFF spike streams.
- `neuron_model`: spike streams from one selected neuron model.

Show all options:

```bash
python scripts/event_transform.py --help
```

Run a guided prompt that asks only the follow-up options relevant to the
selected encoding:

```bash
python scripts/event_transform.py --interactive
```

Generate mechanoreceptor-encoded data:

```bash
python scripts/event_transform.py \
  --encoding-type mechanoreceptor
```

Generate sigma-delta-encoded data:

```bash
python scripts/event_transform.py \
  --encoding-type sigma_delta
```

Generate neuron-model-encoded data (with configurable upsampling):

```bash
python scripts/event_transform.py \
  --encoding-type neuron_model \
  --neuron-model MN_neuron \
  --upsample-strategy linear \
  --upsample-dt-s 0.001
```

Common encoding CLI options:
- `--data-path`: input folder for source tactile files (default `data/100Hz`).
- `--data-files`: one or more input files relative to `--data-path`.
- `--output-path`: explicit output pickle path override.

Default output filenames (inside `--data-path`):
- `mechanoreceptor_encoded.pkl`
- `sigma_delta_encoded.pkl`
- `<NEURON_MODEL>_encoded.pkl` for neuron-model mode, for example
  `MN_neuron_encoded.pkl`

## Encoded Data Analysis

Use `scripts/analyse_encoding.py` to visualize all encoded files created by
`event_transform.py`.

Run a guided prompt to select data path, file pattern, and plotting options:

```bash
python scripts/analyse_encoding.py --interactive
```

Analyze all encoded files in `data/100Hz`:

```bash
python scripts/analyse_encoding.py
```

Customize input/output and sampling:

```bash
python scripts/analyse_encoding.py \
  --data-path data/100Hz \
  --pattern "*_encoded.pkl" \
  --samples-per-letter 5 \
  --output-root figures/encoding_analysis
```

What the analysis script does:
- Scans encoded pickle files by glob pattern.
- Infers schema from keys (`fa/sa`, `ON/OFF`, or `spikes`).
- Samples trials per letter and generates per-sample plots.
- Writes figures to `figures/encoding_analysis/<encoded_file_stem>/`.

When using the project virtual environment directly, run:

```bash
/home/username/.virtualenvs/pytorch/bin/python scripts/event_transform.py --help
/home/username/.virtualenvs/pytorch/bin/python scripts/analyse_encoding.py --help
/home/username/.virtualenvs/pytorch/bin/python scripts/event_transform.py --interactive
/home/username/.virtualenvs/pytorch/bin/python scripts/analyse_encoding.py --interactive
```

## Installation

Create and activate a Python environment, then install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If your system does not provide a `python` executable, use `python3` in the
commands below.

For CUDA acceleration, install the PyTorch build that matches your CUDA runtime
before or after installing the remaining requirements.

## Quick Start

Run the default experiment with all letters, mechanoreceptor encoding, BPTT, one
repetition, and 450 recurrent hidden neurons:

```bash
python scripts/braille_reading_rsnn.py
```

Run a short binary classification experiment:

```bash
python scripts/braille_reading_rsnn.py \
  --letters A B \
  --epochs 10 \
  --nb_hidden 50
```

Run e-prop with a validation split:

```bash
python scripts/braille_reading_rsnn.py \
  --eprop \
  --eprop_mode frenkel \
  --validation \
  --letters A B C \
  --epochs 50
```

Run sigma-delta encoding at threshold 5:

```bash
python scripts/braille_reading_rsnn.py \
  --encoding_type sigma-delta \
  --threshold 5
```

Use selected taxels only:

```bash
python scripts/braille_reading_rsnn.py \
  --selected_channels 0 1 2 5 8
```

Disable CUDA explicitly:

```bash
python scripts/braille_reading_rsnn.py --no-cuda
```

See the complete parser help at any time:

```bash
python scripts/braille_reading_rsnn.py --help
```

## Main CLI Reference

The script uses `argparse` and keeps most experiment settings available from the
command line. Defaults below reflect `scripts/braille_reading_rsnn.py`.

### Paths

| Argument | Default | Description |
| --- | --- | --- |
| `--input_data_path` | `./data/100Hz/` | Folder containing encoded input pickle files. |
| `--fig_path` | `./figures` | Root folder for generated figures. |
| `--model_path` | `./models` | Root folder for saved model files. |
| `--results_path` | `./results` | Root folder for metrics, traces, and parameter JSON. |
| `--log_path` | `./logs` | Root folder for run logs. |

### Run Control

| Argument | Default | Description |
| --- | --- | --- |
| `--cuda`, `--no-cuda` | CUDA enabled | Use GPU if available, or force CPU with `--no-cuda`. |
| `--debug` | off | Enables detailed diagnostics and sets `--log_level DEBUG`. |
| `--log_level {DEBUG,INFO,WARNING,ERROR}` | `INFO` | Console and file logging verbosity. |
| `--seed <int>` | unset | Fix NumPy/PyTorch/random hash seeds for reproducibility. |
| `--dtype {float32,float64}` | `float32` | FP32 standard; explicit FP64 scientific verification. Native FP16/BF16 and autocast are rejected by the current contract; mixed precision requires separate validation. |
| `--epochs <int>` | `50` | Number of training epochs. |
| `--repetitions <int>` | `1` | Number of independent repeated training runs. |
| `--batch_size <int>` | `128` | Training and evaluation batch size. |
| `--learning_rate <float>` | `0.0001` | Optimizer learning rate. |
| `--validation` | off | Create a validation split from training data. |
| `--early_stop_epochs <int>` | `0` | Initial epoch window for adaptive early stopping; `0` disables it. |
| `--early_stop_threshold <float>` | `5.0` | Percentage points above chance required during the early-stop window. |

Without `--validation`, data is split 80% train and 20% test. With
`--validation`, the split is approximately 70% train, 20% validation, and 10%
test. Validation drives epoch and repetition selection; each selected model is
then evaluated on test. Without validation, the final completed epoch is
retained and training accuracy selects artifacts across repetitions. Test is
never used to select epochs or repetitions.

### Data and Encoding

| Argument | Default | Description |
| --- | --- | --- |
| `--letters <labels...>` | all 26 letters plus `Space` | Restrict classification to a subset, for example `--letters A B Space`. |
| `--encoding_type {mechanoreceptor,sigma-delta}` | `mechanoreceptor` | Choose FA-I/SA-II mechanoreceptor spikes or sigma-delta ON/OFF events. |
| `--threshold {1,2,5,10}` | `2` | Sigma-delta event threshold. Ignored for mechanoreceptor encoding. |
| `--time_bin_size <int>` | `1` | Time-bin size in milliseconds. |
| `--selected_channels <ints...>` | `0` through `11` | Taxel indices to keep. Each taxel contributes two input channels. |

Mechanoreceptor encoding uses FA and SA channels. Sigma-delta encoding uses ON
and OFF channels. In both cases, `params["nb_inputs"]` is derived from selected
taxels as `2 * len(selected_channels)`.

### Network Architecture

| Argument | Default | Description |
| --- | --- | --- |
| `--nb_hidden <int>` | `450` | Number of recurrent hidden neurons. |
| `--nb_input_copies <int>` | `1` | Number of copies for each input channel. |

### Learning Algorithm

| Argument | Default | Description |
| --- | --- | --- |
| `--eprop` | off | Use e-prop instead of BPTT. |
| `--eprop_mode {frenkel,bellec,experimental,traditional}` | `frenkel` | E-prop variant. Legacy aliases are `experimental=frenkel` and `traditional=bellec`. |
| `--gamma <float>` | `15.0` | BPTT fast-sigmoid scale and Frenkel triangular STE amplitude. Bellec mode uses its paper-specific fixed pseudo-derivative normalization. |

Default training uses BPTT. `--eprop` switches to the online e-prop path.

BPTT retains the batch-mean `NLLLoss` convention. Bellec and Frenkel e-prop
instead sum their manual gradients over the batch and all selected error
timesteps. E-prop learning rates are therefore tied to the configured batch
size and output window; increasing either generally requires retuning the
learning rate. The project does not implement or plan ReckOn's per-timestep
stochastic integer-weight update machinery.

### Neuron Dynamics

| Argument | Default | Description |
| --- | --- | --- |
| `--tau_mem <float>` | `0.06` | Membrane time constant in seconds. |
| `--tau_mem_rec <float>` | `0.06` | Recurrent membrane time constant in seconds. |
| `--tau_ratio <float>` | `10` | Ratio used for synaptic time constant calculation. |
| `--ref_per_ms <float>` | `3.0` | Refractory period in milliseconds. |
| `--ref_per_timesteps <int>` | unset | Deprecated timestep-based refractory override. |
| `--lower_bound <float|None>` | `None` | Optional membrane-potential lower clamp. |
| `--threshold_noise_std <float>` | `0.0` | Random spike-threshold noise standard deviation. |
| `--spike_threshold <float>` | `1.0` | Neuron spike threshold. |
| `--soft_reset` | off | Subtract threshold after a spike instead of hard reset to zero. |
| `--synapse` | off | Enable synaptic current dynamics. |
| `--linear_decay` | off | Use linear rather than exponential decay. |

`--ref_per_ms` is the preferred refractory-period interface. If
`--ref_per_timesteps` is explicitly set, it takes priority and the effective
millisecond value is derived from `--time_bin_size`.

In both canonical LIF e-prop modes, hidden eligibility uses `tau_mem_rec` and
the output trace uses `tau_mem`; there are no independent trace-time CLI
parameters. During refractoriness the model continues integrating membrane and
synaptic current while suppressing spike emission. Bellec's pseudo-derivative
is additionally zero on refractory steps.

### Weights, Trainability, and Regularization

| Argument | Default | Description |
| --- | --- | --- |
| `--fwd_weight_scale <float>` | `1.0` | Forward weight initialization scale. |
| `--weight_scale_factor <float>` | `0.02` | Recurrent weight scale factor. |
| `--train_rec_ff <bool>` | `true` | Train recurrent-layer input weights. |
| `--train_rec_rec <bool>` | `true` | Train recurrent-layer recurrent weights. |
| `--train_out_ff <bool>` | `true` | Train readout-layer feed-forward weights. |
| `--reg_spikes <float>` | `0.0015` | L1 spike regularization coefficient. |
| `--reg_neurons <float>` | `0.001` | L2 coefficient for squared batch-mean hidden spike counts per neuron. |
| `--gradient-sample-interval N` | `0` | Opt-in BPTT first-batch component-gradient diagnostics at epoch 1, multiples of N, and final scheduled epoch. |
| `--validation-samples` | off | Opt-in same-forward validation sample journal v2; requires expected-accuracy validation training. |
| `--quantize_weights [BITS]` | `None` | Symmetric weight quantization, 1-64 bits (1 is binary); bare flag selects 8. |

**Hidden-spike regularization (BPTT).** With hidden spike counts
\(n_{ih}\) summed over the full sequence, L1 is the mean of \(n_{ih}\)
over samples and neurons. L2 is the mean over neurons of the squared
batch-mean count: `spike_counts.mean(dim=0).square().mean()`.
Unlike the historical sum-before-squaring penalty, this does not scale
quadratically with batch size. At a batch size of 128, the new L2 is
1/16384 of the old L2 for identical spikes and coefficient. Retune
regularization coefficients for the new objective; old HPO results are
not directly comparable. E-prop does not use these BPTT penalties.

See [RSNN diagnostics development plan](docs/rsnn_metric_diagnostics_plan.md)
for the current research roadmap and progress tracker.

**Weight quantization.** Omit the argument for unquantized training, or use
`--quantize_weights 4`, `--quantize_weights 8`, etc. To explicitly disable
quantization when resuming, pass `--quantize_weights None`. Old boolean settings
are interpreted as `True -> 8` and `False -> None`.

For bit depth `b >= 2`, let `M = 2**(b-1) - 1`. The normalized weight
grid is `{-M, ..., 0, ..., M} / M`: equal positive and negative levels,
exact zero, endpoints -1 and +1, and `2**b - 1` nominal levels.
One code is unused relative to the full b-bit code space: preserving
sign symmetry and exact zero is more useful than an extra asymmetric
level, especially for representing inactive synapses.
The 1-bit setting instead uses the true binary codebook {-1, +1}.
Three states cannot be encoded in one bit, so exact zero is deliberately
excluded at this precision. Negative weights map to -1, nonnegative
weights to +1 (the exact-zero tie is resolved deterministically towards
+1). This preserves the bit budget and equal positive/negative codebook
sizes; it does not guarantee equal counts of positive and negative
weights in a trained network. The 2-bit setting is ternary {-1, 0, +1}.
For example, 4 bits give 15 levels, and 8 bits give 255 levels.
For b >= 2, quantization uses clipping followed by nearest-level rounding
(ties to even), without decimal truncation or a materialized lookup table. The forward
pass and weight exports use this grid, while optimization retains floating-point
master weights via the straight-through estimator.

Bit depths through 64 are accepted, but effective numerical precision is
limited by the floating-point dtype and intermediate arithmetic. This is
not an integer storage/computation implementation or a guarantee of
2**64 - 1 distinguishable floating-point levels.

The same software quantization rule applies regardless of target hardware,
neuron model or learning rule. FeNeL uses 8-bit hardware weights; this is
a reference for nominal precision, not a separate software quantization mode
or a claim of bit-exact hardware emulation.

Previous runs using the asymmetric grid (or three-decimal rounding) are
not numerically reproduced by the new quantizer. Resume metadata records
the new scheme, nominal levels, range and step.

Boolean trainability arguments accept values like `true`, `false`, `1`, `0`,
`yes`, and `no`:

```bash
python scripts/braille_reading_rsnn.py \
  --train_rec_rec false \
  --train_out_ff true
```

### Prediction and Artifacts

| Argument | Default | Description |
| --- | --- | --- |
| `--random_tie_breaking` | off | Randomize discrete class predictions when scores tie. |
| `--evaluation-metric {legacy_accuracy,expected_accuracy}` | `legacy_accuracy` | Use discrete accuracy or uniform expected tie accuracy for evaluation and validation checkpoint selection. |
| `--save_artifacts_for {all,best,none}` | `best` | Control saving of model-weight and trace artifacts. |

Artifact modes:
- `all`: save model weights and traces for every repetition.
- `best`: save model weights and traces only for the globally best repetition.
- `none`: skip model-weight and trace artifacts; metrics are still saved.

## Resume and Inference

Warm-start from the sole versioned `best_model_*.pt` checkpoint in a previous run:

```bash
python scripts/braille_reading_rsnn.py --resume-run-id <run_id>
```

Resume from a specific checkpoint:

```bash
python scripts/braille_reading_rsnn.py \
  --resume-run-id <run_id> \
  --resume-model-name best_model_50_neurons_A_B_rep_1.pt
```

Run evaluation and plotting without further training:

```bash
python scripts/braille_reading_rsnn.py \
  --resume-run-id <run_id> \
  --inference-only
```

Restoration behavior (D08/D28/D29/D32, accepted):
- Runtime defaults are loaded from `results/<run_id>/experiment_parameters.json`.
- Checkpoints contain master tensors and verified scientific/data/split metadata; legacy layer-object checkpoints are rejected by normal loading.
- Multiple checkpoints require an explicit `--resume-model-name`; no newest-file guess.
- Explicit runtime overrides are allowed, but incompatible scientific settings, dtype, source data, maps or split are rejected. The selected source split is reused to avoid test leakage.
- Warm start initializes a new optimizer and RNG schedule. Inference restores the selected model only. Exact training continuation is not implemented.
- Selected-model schema v2 includes explicit autapse topology; v1 is supported only with autapses disabled. See [the persistence protocol](docs/rsnn_performance_p3_checkpoint_protocol.md) and [model conventions](docs/rsnn_model_conventions.md) for the narrow explicit trusted legacy migration and acceptance scope.

Accepted aliases:
- `--resume-training` and `--resume_training` for `--resume-run-id`
- `--inference_only`, including forms like `--inference_only=true`

## Outputs

Each invocation creates a separate run folder under the configured roots.
Automatically generated run IDs use `YYYYMMDD_HHMMSS_ffffff_PID`
(e.g. `20261209_115530_123456_27184`), combining a local timestamp with
microsecond resolution and the process ID. This prevents independent training
processes started in the same second from sharing their artifact directories.
An automatically generated ID that already exists in the results root is
rejected rather than silently reused. NNI can still supply an explicit trial
ID, and existing checkpoints remain addressable via their original run IDs.

```text
results/<run_id>/
models/<run_id>/
figures/<run_id>/
logs/<run_id>/
```

Important files include:
- `results/<run_id>/experiment_parameters.json`
- `logs/<run_id>/training_log_<run_id>.txt`
- `results/<run_id>/braille_reading_rsnn_*_rep_*.npz`
- `models/<run_id>/best_model_*_rep_*.pt`, when artifact saving is enabled
- `results/<run_id>/best_model_weights_*_rep_*.npz`, when artifact saving is enabled
- `results/<run_id>/best_model_traces_*_rep_*.npz`, when trace saving is enabled
- `figures/<run_id>/*confusion_matrix*.pdf`
- `figures/<run_id>/*network_activity*.pdf`

The metrics `.npz` files keep epoch-selection history separate from final
evaluation: `acc_validation` is populated for train/validation/test runs;
`acc_test` is empty for new runs because test is not evaluated per epoch.
`test_accuracy` is the configured evaluation metric of the selected model;
`test_accuracy_expected` and `test_accuracy_discrete` distinguish uniform
tie expectation from discrete predictions. Predictions, labels and
`network_input` refer to the test split.

The trace `.npz` files include `record_mode` metadata and spike/membrane traces
for later analysis.

### Multiclass training diagnostics (schema v5)

Loss histories: `loss_train` (total), `loss_train_classification` (NLL),
`loss_train_reg_spikes` and `loss_train_reg_neurons` (weighted terms),
`reg_train_spikes_raw` and `reg_train_neurons_raw` (unweighted terms), and
`loss_validation_classification`. Reported epoch training losses are sample-size-weighted means of actual batch objectives; validation is sample-weighted. The optimized per-batch objective is unchanged. The legacy unweighted batch-mean fields remain available for historical comparisons. Batch-dependent regularizers are not recomputed as a dataset-wide objective. E-prop reports its
existing monitoring NLL, not its manual gradient objective; weighted
regularization terms are zero and unweighted terms are not applicable.

The `train_online_`, `train_epoch_` and `validation_` prefixes distinguish
pre-update optimization batches, end-of-epoch training-set evaluation, and
end-of-epoch validation. Each prefix
records expected accuracy (micro, macro, per class), class sample counts,
mean and median true-class margin, mean per-class margin, positive/zero/negative
margin fractions, mean correct and strongest incorrect scores, mean and
total incorrect scores, tie fraction, output-silent fraction, hidden spikes
per sample per neuron, and normalized entropy of softmax(scores).
Online and epoch-end classification NLL are sample-weighted; validation NLL
is saved as `loss_validation_classification`. Entropy is a score-based
ambiguity diagnostic, not a calibrated probability estimate. Per-class
arrays have shape [epochs_completed, num_classes] and follow `class_labels`.
Absent classes and nonapplicable e-prop output silence/raw regularization are
NaN in NPZ and null in JSON. Diagnostic collection reuses the optimization
and evaluation forward passes. `--train-eval-interval N` controls full
training-set evaluation: 1 evaluates every epoch, 5 evaluates every fifth
epoch and the last scheduled epoch, and 0 disables it during optimization.
Ordinary training and controlled research grids default to 5; learning-rate
and encoding HPO default to 0. Validation remains every epoch; selected-model evaluation is
unchanged. `acc_train` always means sample-weighted online expected
accuracy. The separate `train_epoch_accuracy` history uses the configured
evaluation metric and `train_epoch_evaluated` flags measured epochs.
Skipped fixed-weight diagnostics are epoch-aligned NaNs (JSON null).
Training-evaluation RNG is isolated. The legacy early-stop rule requires
interval 1; keep early stopping disabled in the expected-accuracy mode.
Each repetition also writes `epoch_metrics_rep_NNN.jsonl`, one record
per epoch, with all diagnostics, loss decomposition and wall-clock timings.
The intermediate HPO training accuracy is online expected accuracy;
the final HPO training accuracy remains selected-model evaluation.

Scores are output spike counts for BPTT and summed membrane-softmax
probabilities for e-prop, using the configured classification window.
Expected accuracy assigns 1/k when the true class is one of k exact maximum
ties, otherwise 0; a unique correct winner gets 1. It is independent of
discrete prediction sampling for fixed scores. Macro accuracy weights classes
present in the split equally. Expected-accuracy selection skips tie draws
and isolates evaluation RNG; discrete exported predictions still follow
`random_tie_breaking`. Confusion matrices show discrete prediction accuracy.
Use `--validation --evaluation-metric expected_accuracy` for ordinary
training or `--evaluation-metric expected_accuracy` for learning-rate HPO.
Keep legacy early stopping disabled in this mode pending its redesign.

Metadata records the evaluation mode, loss-objective version, score type,
class order, coefficients, aggregation rules, completed epoch count, and
first/best epoch. Equal validation maxima select the last epoch. HPO JSON
summaries retain selected- and final-epoch diagnostics; full histories are
saved even with `--save_artifacts_for none`. Historical artifacts without
these fields must not be interpreted as using the normalized L2 objective.
Schema v2 results used the normalized L2 objective but the old training
accuracy aggregation; schema v3 records `full_training_set_at_epoch_end`.
Schema v4 introduced `online_sample_mean_expected_accuracy` and the separate
fixed-weight evaluation cadence. Schema v5 retains these and changes reported epoch loss aggregation to sample-weighted batch objectives, with legacy means explicitly preserved. Compare training accuracy curves only
when aggregation semantics match.

## Controlled multiclass experiment

Use the fixed-grid runner to study learning rate and normalized L2 strength
without adaptive HPO or NNI. Select the classes explicitly. Example six-class
pilot (replace letters with the intended class set):

```bash
python scripts/run_controlled_rsnn_experiment.py --letters G H I J K L --dry-run
CUDA_VISIBLE_DEVICES=0 python scripts/run_controlled_rsnn_experiment.py --letters G H I J K L
```

Defaults: three learning rates (0.00191660247, 0.01, 0.07944159) crossed with
three L2 coefficients (0, 0.001, 0.01), fixed L1 = 0.0015, 12 hidden neurons,
8-bit quantization, 128-sample batches, 30 epochs, repetition seeds 42–44 and
split seed 42. The binary historical experiment informed the LR choices;
these are hypotheses, not established multiclass optima. All conditions use
expected validation accuracy, no early stopping and the same paired seeds.
This makes 9 conditions, 27 repetitions and 810 planned epochs.
The L2=0 arm still includes the fixed L1 penalty. Adjust grid arguments,
class order, hidden size, epochs, quantization or seeds as needed; use
`--help` for options. By default, one condition runs on one visible GPU (or `--cpu`). Dry runs
print the plan without launching training or writing results. For multiple GPUs,
use `--gpu-indices 0 1 --trials-per-gpu 2` (four concurrent conditions), or
`--gpu-slots 0:4 1:2` (six concurrent conditions, asymmetric capacity).
`--threads-per-job 2` limits numerical-library/PyTorch CPU threads per worker;
`--cpu --cpu-jobs 2` enables CPU-only parallel execution. GPU indices refer
to PCI bus ordering by default; an inherited `CUDA_VISIBLE_DEVICES` mask is
respected. Each condition, including its paired seeds, runs in a fresh process
with one visible GPU. The scheduler records device assignment, worker PID,
status, elapsed time and separate worker logs. Failed conditions do not enter
a final ranking; other conditions may finish and an incomplete grid exits
nonzero. Ctrl-C/SIGTERM cleans up owned process groups. Benchmark memory and
throughput before increasing concurrency; capacity is a user-provided limit,
not an automatic memory reservation. Different GPU models can affect timings
and numerical reproducibility, so hardware-sensitive comparisons may require
repetition on the same GPU.

The new `results/controlled_rsnn_*/` directory contains the experiment
plan, per-condition status and validation-only ranking, plus existing
per-repetition schema-v4 NPZ, JSONL and JSON summaries. Test metrics are retained
for diagnostics but excluded from the ranking. Compare learning trajectories,
class separation, tie and silence fractions, and loss decomposition before
choosing another HPO or changing the loss/early-stop policy.

### Live monitoring and offline analysis

The read-only monitor supports older schema-v3 logs and completed NPZs as
well as schema-v4/v5 epoch journals. It does not import PyTorch or read test
metrics. Run from a second terminal. **If a scheduler is still running
(including queued conditions), do not update its source checkout.** Instead
fetch the new revision and use a separate detached Git worktree for analysis.

```bash
RUN="$(realpath results/controlled_rsnn_<your_run_id>)"
git fetch origin
git worktree add --detach /tmp/rsnn-monitor "$TOOL_SHA" # set TOOL_SHA to a reviewed tool revision
watch -n 10 python /tmp/rsnn-monitor/scripts/monitor_controlled_rsnn.py "$RUN"
python /tmp/rsnn-monitor/scripts/monitor_controlled_rsnn.py "$RUN" --output /tmp/rsnn_analysis_01 --plots
```

The output includes per-condition progress, median recent batch and epoch
durations, observed rolling epochs/minute by GPU, CSV histories, summary
JSON and diagnostic plots. NPZ values take precedence over JSONL, which
takes precedence over rounded log values. Missing diagnostics from older
incomplete repetitions remain missing. Each export needs a new directory.

The monitor also exports `repetitions.csv` (best and latest epoch diagnostics,
with explicit full-budget and exact-source flags) and `paired_l2_comparisons.csv`
(within-LR contrasts versus L2=0, matched by seed, using only exact full-budget
histories). GPU mismatches are reported, not silently treated as controlled.
Per-epoch timing from journals/NPZ is preferred to log timestamp differences.
Batch timing includes host and data loading overhead, not isolated CUDA kernels.

For a versioned, lightweight, validation/training-only exchange archive, use
`python /tmp/monitor_controlled_rsnn.py "$RUN" --research-zip /tmp/research.zip`.
It also discovers ordinary and grouped HPO result folders. See
[research export schema v1](docs/research_export_schema.md) for identity,
missingness, timing boundaries, provenance, known historical limitations
and the early-stopping adapter contract. This is separate from the existing
watch/CSV/plot command. Do not copy a newer training checkout over a live run.

The additive diagnostics introduced in schema v4 and retained in v5 include per-class NLL, lower-tail margin
percentiles and per-class margin medians/positive fractions. Optional
`--weight-telemetry` captures master and actual effective quantized weight
changes once per epoch, without extra inference. It is disabled by default;
GPU overhead is not yet benchmarked. HPO retains training-evaluation
interval 0, research interval 5. No stopping policy is implemented here.

For concurrency benchmarking after the current grid, hold model, data,
seeds, conditions, evaluation interval and epoch budget constant. Run a
small complete grid under slot configurations 0:2 1:1, 0:2 1:2, and 0:4 1:2;
compare complete-grid epochs/minute and temperatures. The scheduler records
wall time in `scheduler_timing.json`. Do not launch competing benchmark
runs while the primary grid is active. More slots do not necessarily
increase throughput, and GPU architecture/thermal differences matter.
Early-stopping research is deferred to a separate workstream.

### Optional research instrumentation and offline tools

Both optional flags are available in the ordinary CLI, controlled runner and
shared programmatic NNI backend; HPO launcher defaults and search space remain
unchanged. The controlled grid also supports `--reg-spikes-grid` (crosses LR,
L1 and L2, preserving the scalar L1 default). Use `--dry-run` to review plans;
no new campaign is authorized by this documentation.

`--gradient-sample-interval N` observes actual coefficient-weighted BPTT
master gradients without replacing the optimizer gradient. It rejects e-prop
and inference-only runs. `--validation-samples` writes
`validation_samples_rep_NNN.jsonl` with actual ordered encoded source-row
IDs, dataset/preprocessing/split provenance, scores and detached statistics.
No test records, extra forward or extra tie draws. BPTT counts and e-prop
summed probabilities are distinct; offline sample analysis supports BPTT
only. See the linked schemas and integration gates before use.

From a separate reviewed tools checkout, export aggregate ZIP v1 with the
monitor, run `scripts/analyze_controlled_rsnn.py` for exact complete-grid
analysis and `scripts/analyze_validation_samples.py export/analyze` for an
optional linked BPTT companion v2. Historical v1 companions remain readable.
Benchmark planning/orchestration is separate, preview-only unless explicitly
executed; do not infer corrected input equivalence from a historical pilot.

## Analysis Utilities

Rank experiments by validation accuracy for each hidden-neuron count:

```bash
python scripts/find_best_experiments.py \
  --results-root ./results \
  --metric validation_accuracy \
  --top-k 3
```

Plot performance scaling from an exploration directory:

```bash
python scripts/analyze_exploration_results.py \
  --exploration-dir ./results/<exploration_run> \
  --output-dir ./figures \
  --title "Hidden-neuron sweep"
```

Analyze circuit-level spike exports:

```bash
python scripts/analyze_circuit_spike_mapping.py \
  --experiment-id <run_id> \
  --rep 1 \
  --write-report
```

Visualize mechanoreceptor-encoded samples:

```bash
python scripts/analyse_mechanoreceptor_encoding.py
```

That script currently has no CLI arguments; edit `data_path`, `file_name`, or
`nb_of_leters_to_visualize` in the script if needed.

## Testing

Run the full test suite:

```bash
python -m pytest scripts/tests
```

Run the smoke subset:

```bash
python -m pytest scripts/tests -m smoke -q
```

The GitHub Actions health check lives at `.github/workflows/health-check.yml`
and runs the complete CPU test suite once on Python 3.11 for pull requests
and pushes to main. The smoke subset is available for quick local checks.
Tests use synthetic data and mocked NNI reporting; NNI is required only for
actual NNI trials, not to run the test suite. Integration tests exercise real
CPU optimizer updates for BPTT and both e-prop variants, checkpoint round-trips,
quantized forward/export consistency, sample-weighted accuracy and stratified
splits. With validation enabled, model selection must not access the test set.

## Citation

### Core project publication

Müller-Cleve, S. F., Fra, V., Khacef, L., Pequeño-Zurro, A., Klepatsch, D., Forno, E., Ivanovich, D. G., Rastogi, S., Urgese, G., Zenke, F., & Bartolozzi, C. (2022).
*Braille letter reading: A benchmark for spatio-temporal pattern recognition on neuromorphic hardware*.
Frontiers in Neuroscience, 16, 951164.
DOI: [10.3389/fnins.2022.951164](https://doi.org/10.3389/fnins.2022.951164)

Optional BibTeX:

```bibtex
@article{mullercleve2022braille,
    author = {M{\"{u}}ller-Cleve, Simon F. and Fra, Vittorio and Khacef, Lyes and Peque{\~{n}}o-Zurro, Alejandro and Klepatsch, Daniel and Forno, Evelina and Ivanovich, Diego G. and Rastogi, Shavika and Urgese, Gianvito and Zenke, Friedemann and Bartolozzi, Chiara},
    doi = {10.3389/fnins.2022.951164},
    eprint = {2205.15864},
    issn = {1662-453X},
    journal = {Frontiers in Neuroscience},
    keywords = {Braille reading,benchmarking,event-based encoding,neuromorphic hardware,spatio-temporal pattern recognition,spiking neural networks,tactile sensing},
    month = {nov},
    title = {{Braille letter reading: A benchmark for spatio-temporal pattern recognition on neuromorphic hardware}},
    url = {https://www.frontiersin.org/articles/10.3389/fnins.2022.951164/full},
    volume = {16},
    year = {2022}
}
```

### E-prop-related references

The current implementation supports two e-prop modes, `frenkel` and `bellec`.

- Bellec, Scherr, Subramoney, et al., *A solution to the learning dilemma for recurrent networks of spiking neurons*, Nature Communications (2020).
  DOI: 10.1038/s41467-020-17236-y
- Frenkel and Indiveri, *ReckOn: A 28nm Sub-mm2 Task-Agnostic Spiking Recurrent Neural Network Processor Enabling On-Chip Learning over Second-Long Timescales*, ISSCC (2022).
  DOI: 10.1109/ISSCC42614.2022.9731734


### Learning-rate HPO (NNI)

Training-parameter HPO is separate from encoding HPO. Install NNI only in
an environment used for optimization (NNI 3.0 requires setuptools <81 for
its legacy CLI). Use the existing encoded mechanoreceptor pickle, not
raw sensor data. From the repository root:

```bash
python scripts/nni_training_param_optimization.py --dry-run
python scripts/nni_training_param_optimization.py --quick
python scripts/nni_training_param_optimization.py
```

The default is G/H, 3 hidden neurons, BPTT, 8-bit weights, linear decay,
lower bound -1, 128 batch size, 30 epochs and no early stopping. TPE searches
learning rate log-uniformly from 0.001 to 1 (30 trials, 8 startup trials).
Four concurrent trials use GPU indices 0 and 1, one visible GPU per trial,
at most two trials per GPU. Adjust `--gpu-indices`, `--concurrency` and
`--trials-per-gpu` for available memory. Use `--cpu` for a CPU-only check.
`--encoded-data` overrides the default data/100Hz/mechanoreceptor_encoded.pkl.
`--quick` runs two trials for two epochs with one repetition.

All learning rates use the same stratified 70/20/10 partition (split seed
42), with training seeds 42, 43, 44 independently reset per repetition.
The final NNI objective is the mean of the three best epoch validation
accuracies; failed repetitions invalidate the trial. Intermediate metrics
show the partial running mean and current validation accuracy. Test
accuracy is evaluated only after each repetition and kept out of NNI
metrics. Per-trial `hpo_summary.json` contains test diagnostics, all
repetition metrics and the objective; avoid using test values for manual
hyperparameter selection. GPU execution and asynchronous TPE are not
guaranteed bitwise reproducible. Artifacts are grouped under
`results/hpo_lr_<run_id>/<trial_id>/` (and corresponding other roots).
Full training-set evaluation during HPO optimization is disabled by default
(`--train-eval-interval 0`). Online expected accuracy and validation still run
every epoch, and the selected checkpoint is evaluated on the training set after
training. Use `--train-eval-interval 5` or `1` for explicit research comparisons.
Encoding HPO uses the same zero cadence in its `FIXED_TRAINING_PARAMS`.
The controlled research runner and ordinary training retain the default of 5.
This decision is motivated by the 13:16 six-class pilot snapshot (360 exact
epochs, mean absolute online vs fixed-weight accuracy difference 2.65 pp);
see [the experiment tracker](docs/rsnn_metric_diagnostics_plan.md) for evidence
and caveats. Actual wall-clock savings remain to be benchmarked.

The HPO defaults omit heavyweight checkpoints and traces; normal
training can be rerun with the chosen learning rate for model export.
Use `--save-artifacts-for best` or `all` if you want checkpoint and trace
exports during the search itself (larger disk and runtime cost).
The NNI dashboard defaults to port 8081.


### Offline training-HPO diagnostics

Analyze completed full-budget training trials without starting NNI or using a GPU:

```bash
python scripts/analyze_training_hpo.py --experiment-id YOUR_NNI_ID
python scripts/analyze_training_hpo.py --snapshot PATH_TO_SNAPSHOT.zip
```

The script reads the NNI 3.0 SQLite database in read-only mode and loads
completed per-repetition NPZ histories and trial summaries under results/.
It checks full epoch coverage, seeds, finite values and agreement with
the saved HPO objective. Outputs under results/analysis/ include a JSON
summary, trial/repetition/epoch CSVs, diagnostic plots and a ZIP archive.
Use --validation-size N to additionally compute the expected best-of-epochs
accuracy under independent uniform guesses (an illustrative null, not
a significance test). Use --no-plots for numerical output only.
The analysis does not read test metrics or run training. Ties, output
silence, gradient flow and loss decomposition cannot be established from
the saved accuracy and total loss histories alone.


### Research branch D26/D30/D31 artifact semantics (accepted)

See [the final P3 monitoring protocol](docs/rsnn_performance_p3_monitoring_protocol.md). `best_model_connectivity_*.npz` distinguishes master, unmasked quantized, physically active and mask arrays; deployment must use active matrices plus masks, not the historical `best_model_weights_*.npz` codebook export. New trace schema v2 stores same-forward scores/predictions and explicitly distinguishes readout probabilities from emitted spikes. Trace evaluation has a distinct realization ID from summary metrics. E-prop readout cannot be exported as circuit spikes. Epoch training losses are sample-size-weighted batch objectives, not a change to the optimized loss; legacy unweighted means retained. Validation evidence stays under `results/rsnn_performance/p3/monitoring/`.


### RSNN dynamics and optional autapses (D32/D33)

Recurrent self-connections are disabled by default. To enable trainable, one-timestep-delayed autapses, pass `--allow-autapses` to either training entrypoint; `--no-allow-autapses` explicitly restores the default. The opt-in local e-prop variant includes the effective recurrent diagonal in the eligibility Jacobian, and therefore uses receiver-specific traces even where the original factorization was applicable. Checkpoint and connectivity schema v2 record topology; v1 denotes disabled autapses. D32 was accepted after 275 dedicated and 1,636 full regression tests; default-off matched comparisons were exact. Real-data learning benefits and hardware equivalence are not certified.

The existing LIF operation ordering is retained: leak the previous post-reset membrane, add the current-step synaptic contribution, clamp if configured, threshold with refractory gating, and reset. The recorded membrane is pre-reset. Continuous-time leakage and current integration are simultaneous; the discrete recurrence follows our weighted spike-contribution convention. No new leak-order option is introduced. See [RSNN model conventions](docs/rsnn_model_conventions.md) for derivations, biological motivation, references, limitations and the validation command.


## Formal cumulative P5 closure — 2026-12-17

User accepted the cumulative assessment with all documented caveats. [Evidence register](docs/rsnn_performance_p5_closure.md) and [post-P5 review](docs/rsnn_post_p5_work_packages.md). 144 executions, 264 updates, 72 exact matched pairs, 1935 verified regression records; scoped CUDA BPTT and two-copy CUDA e-prop memory improvements. No additional experiments or P6 implementation; R1 and P5 pins unchanged. Historical status descriptions above are retained as chronological records.
