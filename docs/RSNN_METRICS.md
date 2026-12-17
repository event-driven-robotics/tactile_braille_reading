# RSNN metrics and variable reference (schema v5)

For commands and scientific interpretation, see the [research guide](RSNN_RESEARCH_GUIDE.md). For exact artifact structure, provenance and timing boundaries, see the [research export schema](research_export_schema.md). This reference describes the current implementation in [classification_metrics.py](../utils/classification_metrics.py), [train_snn.py](../utils/train_snn.py), [validate_snn.py](../utils/validate_snn.py) and [weight_telemetry.py](../utils/weight_telemetry.py).

## Scores, predictions and ties

For sample i and class c, let s(i,c) be the actual score used for classification. BPTT uses summed output spike counts; e-prop uses the sum over time of softmax probabilities computed from the readout membrane potentials at each timestep. Both use the configured classification window: the final delayed_output timesteps when positive, otherwise the full sequence. These are not interchangeable score scales. Hidden spike statistics and BPTT hidden regularization use the full sequence, not this window.

Two evaluation modes are supported:

| Mode | Accuracy used for validation/selection | Discrete prediction policy |
|---|---|---|
| legacy_accuracy | Fraction of sampled or deterministic discrete winners that are correct | First maximum when random_tie_breaking is false; uniform choice among exact maximum ties when true |
| expected_accuracy | Mean probability of a correct prediction under uniform choice among exact maximum ties | Same discrete prediction policy when predictions are actually requested; does not drive expected accuracy |

Expected correctness is 1/k when the true class is one of k tied maximum scores, otherwise 0. For a unique correct winner it is 1. Example with class order G/H/I and true class H:

| Scores | True-class margin | Expected correctness | Discrete result with random ties off |
|---|---:|---:|---|
| [2, 5, 1] | 3 | 1 | H |
| [5, 5, 1] | 0 | 1/2 | G |
| [5, 2, 5] | -3 | 0 | G |
| [0, 0, 0] | 0 | 1/3 | G |

A silent six-class BPTT output contributes 1/6 expected correctness; it is not evidence that the network learned. A maximum tie can also occur between incorrect classes, in which case the true-class margin is negative. Exact equality, not approximate equality or a tolerance, defines ties. Expected accuracy is deterministic for fixed scores but stochastic network dynamics can still change scores across runs.

Ordinary training and learning-rate HPO default to legacy_accuracy for compatibility. Opt in using `--evaluation-metric expected_accuracy` (ordinary training also requires `--validation`). Controlled research grids explicitly use expected_accuracy and random tie breaking for requested discrete predictions. `--random_tie_breaking` is the ordinary training flag; it is off by default. This flag does not change the expected-correctness formula. In expected mode, internal checkpoint selection does not sample a discrete winner. When predictions are requested, ties are sampled after all forward passes, so prediction draws cannot change later noisy scores in that evaluation. The evaluation restores PyTorch CPU/selected-device RNG state using fork_rng. Fixed-weight train evaluation isolates its RNG in both modes. Both modes use main's fixed purpose-specific evaluation replay, with independent noise, tie and loader streams; legacy selection retains the discrete accuracy definition. The classification loss uses scores, never the chosen winner.

Final discrete predictions and confusion matrices reflect the discrete prediction policy, not fractional expected counts. An expected accuracy and a sampled discrete accuracy need not match. Do not compare a legacy run and an expected-accuracy run as though their checkpoint selection criteria were identical.

## Model selection and training cadence

With validation, each epoch is evaluated on validation and the **last** epoch attaining the largest configured accuracy is retained. The first occurrence is also recorded for learning-curve analysis. Without validation, retain the final completed epoch; training accuracy selects artifacts across repetitions, never test accuracy. Expected-accuracy training requires validation. Test is evaluated after selecting the model; new acc_test epoch histories are empty. Do not use final test diagnostics for tuning.

Ordinary and controlled research default to `--train-eval-interval 5` (full fixed-weight training evaluation at epochs divisible by 5 plus the last scheduled epoch). A value of 1 evaluates every epoch; 0 disables those passes during training. Learning-rate and encoding HPO default to 0. The final selected-checkpoint evaluation remains separate. Validation still runs each epoch. Legacy early stopping requires interval 1; it is rejected with expected-accuracy training. New stopping policies are not part of this diagnostics pipeline.

| History | Meaning |
|---|---|
| acc_train | Schema v5 sample-weighted **online expected accuracy** from pre-update optimization-batch scores, irrespective of evaluation mode |
| train_online_* | Detached classification diagnostics over the same optimization-batch forward passes (weights change across batches) |
| train_epoch_* | Fixed-weight diagnostics from a separate pass over the training split, at the end of evaluated epochs |
| train_epoch_accuracy | Configured evaluation accuracy for that fixed-weight pass |
| train_epoch_evaluated | Boolean mask of actual fixed-weight evaluations |
| acc_validation | Configured validation accuracy used for epoch selection |
| validation_* | End-of-epoch validation diagnostics, using the current weights; expected diagnostics exist even in legacy selection |
| acc_selection | Ordinary-run alias/history for validation-based selection, when validation is enabled |
| first_best_epoch / best_epoch | One-based first and last occurrence of the best validation value; without validation, first_best_epoch=0 and best_epoch is completed budget |

Online accuracy is not an unbiased estimate of one fixed model's training accuracy. A difference between online and fixed-weight accuracy can reflect within-epoch learning, not an implementation fault. Evaluate the gap only at epochs where both quantities are measured. Skipped fixed-weight measurements remain NaN/null. Discrete accuracy is recorded only when actually computed: expected-mode internal evaluations omit it, and online diagnostics are expected, not sampled discrete predictions.

## Objective and loss components

For BPTT, let n(i,h) be the number of hidden spikes over the full sequence for sample i and hidden neuron h. For actual batch size B and H hidden neurons:

```text
L_cls = mean_i[-log_softmax(scores_i)[true_class_i]]
R_L1  = mean_{i,h}(n(i,h))
R_L2  = mean_h[(mean_i n(i,h))^2]
L_total = L_cls + reg_spikes * R_L1 + reg_neurons * R_L2
```

The implementation uses the actual batch mean before squaring (`spike_counts.mean(dim=0).square().mean()`). It penalizes squared mean activity per neuron, not the mean of individually squared sample counts, nor weight norms. Old sum-before-square L2 scaled with B squared; the new raw L2 is 1/B² of the old one for identical counts. At B=128 that is 1/16384. L1 is unchanged. Retune coefficients rather than combining old/new objectives as equivalent. L2=0 does not disable L1.

| Field | Definition / interpretation |
|---|---|
| loss_train | Sample-weighted mean of actual native batch objectives (v5) |
| loss_train_classification | Sample-weighted classification component (v5) |
| loss_train_reg_spikes | Coefficient-weighted L1 component |
| loss_train_reg_neurons | Coefficient-weighted normalized L2 component |
| reg_train_spikes_raw | Unweighted L1 statistic |
| reg_train_neurons_raw | Unweighted normalized L2 statistic |
| train_online_loss_classification | Sample-weighted NLL diagnostic from optimization scores |
| train_epoch_loss_classification | Sample-weighted NLL at the fixed-weight training evaluation |
| loss_validation_classification | Sample-weighted validation NLL; unregularized classification diagnostic |

The separately recorded components and actual total use the same sample weights; their decomposition can differ by native addition roundoff. For v5 FP32 archive checks, the explicit gamma_2 bound applies to the two nonnegative additions. Scientific exact comparisons retain exactness. Historical mean-of-batch-means fields are retained under explicit legacy names; they can differ on a short final batch. The sample-weighted batch regularizer is not a recomputed dataset-wide L2 objective. Comparing total losses across regularization strengths confounds classification with regularizer magnitude; a large loss share is not a measurement of gradient norms. For e-prop, the training loss is the existing monitoring NLL; the manual e-prop gradient is not derived from this BPTT objective. BPTT weighted regularization components are zero and raw terms not applicable in e-prop.

### Activity penalties and total emitted spikes

L1 is an additive per-spike charge on hidden activity (at fixed H, proportional to total hidden spikes per sample). Current L2 squares each neuron's batch mean before averaging, so it equals the square of overall mean hidden activity plus the across-neuron population variance of mean counts. It penalizes concentrated average activity; it is not the square of the network's total spike count. Neither penalty directly includes output spikes. For count n(i,h), the weighted derivatives are lambda1/(B*H) and 2*lambda2*mean_i(n(i,h))/(B*H), not the corresponding weight-gradient or Adamax update ratios.

For full-window BPTT only (score_type=output_spike_count, classification_window_steps=0), mean total hidden spikes per sample = H * validation_hidden_spikes_mean, mean output spikes = validation_score_correct_mean + validation_score_incorrect_total_mean, and emitted network total is their sum. With sample capture the corresponding per-sample total is H * hidden_spikes_mean + sum(scores). Excludes external input events. A delayed window or e-prop scores cannot establish full-sequence output spike totals; require explicit spike counts, otherwise unavailable. Compare total spikes rather than per-neuron means when changing architecture. This is a spike-efficiency measure, not measured energy. See [accuracy and spike efficiency research plan](rsnn_efficiency_research_plan.md) for the audited formulas, alternative objectives, factorial experiment and proposed Pareto selection; no training or selection semantics changed.

## Classification diagnostics

Each applicable prefix (train_online_, train_epoch_, validation_) combines the suffix below with its evaluation population. All scalar diagnostics are sample-weighted except the explicitly macro or percentile statistics. Accuracy, fractions and normalized entropy are reported as fractions, not percentages. NLL uses natural logarithms. Class vectors use the recorded class_labels order and have shape [epochs_completed, num_classes] in NPZ.

| Suffix | Definition | Interpretation |
|---|---|---|
| accuracy_expected | Mean expected correctness | Overall accuracy, independent of discrete tie draws for fixed scores |
| accuracy_expected_macro | Mean of per-class expected accuracies over present classes | Equal weight for each present class |
| accuracy_expected_per_class | Expected correctness averaged within each class | Class-specific learning; not a confusion matrix |
| accuracy_discrete | Actual discrete accuracy, if computed | May differ from expected accuracy |
| class_sample_count | Samples for each class | Check coverage and weighting |
| margin_mean / margin_median | Mean/median of true score minus largest incorrect score | Positive = unique correct winner; zero = true-class tie; negative = a wrong score is larger |
| margin_p10 / margin_p25 | 10th/25th sample margin percentiles (linear percentile) | Lower tail, difficult samples; not a percentile of per-class means |
| margin_mean_per_class / margin_median_per_class | Mean/median margin within class | Identify classes with weak separation |
| margin_positive_fraction_per_class | Fraction of strictly positive margins within class | Fraction of unique correct winners within class |
| margin_positive_fraction / margin_zero_fraction / margin_negative_fraction | Fractions of margins >0, =0, <0 | Sum to 1; zero fraction is not necessarily the total tie fraction |
| score_correct_mean | Mean true-class score | Readout activity for the correct class |
| score_incorrect_max_mean | Mean of the strongest incorrect score for each example | Most relevant competitor |
| score_incorrect_mean | Mean score over all incorrect neurons and samples | Average off-target activity |
| score_incorrect_total_mean | Mean summed incorrect score per example | Depends on number of classes |
| tie_fraction | Fraction with multiple exact maximum scores | Includes ties between incorrect classes |
| output_silent_fraction | Fraction of BPTT samples with every output score zero | Not applicable to e-prop membrane-probability scores |
| hidden_spikes_mean | Mean full-sequence hidden spikes per sample per hidden neuron | Activity proxy, not firing rate per second or measured energy |
| predictive_entropy_normalized | Mean entropy of softmax(scores) divided by log(number of classes) | Score ambiguity, not calibrated confidence |
| loss_classification | Mean NLL on scores (validation stored as loss_validation_classification) | Sample-weighted classification error |
| loss_classification_per_class | Mean NLL within each class | Highlights poorly separated examples/classes |

Example: a sample with scores [8, 7, 0] and true first class has positive margin 1, despite low average incorrect activity. A sample with scores [8, 9, 0] and the same true class has negative margin -1, even though its average incorrect score (4.5) is less than the correct score (8). This is why the strongest competitor, per-class margins and lower tails matter.

Absent classes have NaN class metrics and zero counts; macro accuracy ignores absent classes. Missing optional diagnostics or non-applicable e-prop quantities are NaN in NPZ and null in JSON, never imputed as zero. Aggregates use existing detached scores and hidden spikes; no extra inference or gradient calculations are required for these diagnostics. The collector retains O(samples) per-sample statistics during aggregation and by default exports only aggregate values. Opt-in `--validation-samples` persists exact score vectors, encoded source-row IDs scoped by dataset, preprocessing and ordered split and detached statistics only for per-epoch validation. See [the companion schema](validation_sample_schema.md) for fractional confusion and across-seed sample analysis. It does not record raw traces or held-out test samples. Per-class NLL, median margins, positive margin fractions and p10/p25 were introduced in schema v4 and retained in v5; old artifacts may not have them.

## Optional weight-change telemetry

Enable `--weight-telemetry` with ordinary training, controlled grids or learning-rate HPO. Disabled by default. For each of input, recurrent and output matrices, four scalar histories use the prefix `weight_{matrix}_`:

| Suffix | Definition |
|---|---|
| master_relative_l2_change | L2 norm of master weight delta divided by L2 norm of previous master (null if denominator is zero) |
| master_mean_abs_change | Mean absolute elementwise change in floating-point master weights |
| effective_changed_fraction | Fraction of actual quantized forward values that changed |
| effective_mean_abs_change | Mean absolute elementwise change in quantized forward values |

The first reference is the initialized weights; later references are the preceding epoch-end values. Effective values use the actual fixed symmetric software quantizer, not nominal integer codes. When quantization is disabled, the legacy unmasked effective fields are unavailable. The five additional v3 topology-aware fields use prefix weight_recurrent_active_: eligible_entries, master_relative_l2_change, master_mean_abs_change, effective_changed_fraction, effective_mean_abs_change. They exclude structural diagonal entries when autapses are disabled; the active effective fields use the actual unquantized masters when quantization is off. This is net epoch-to-epoch change, not total within-epoch movement or gradient magnitude. Master weights may change without crossing a quantization boundary; effective values can also change and return within an epoch without appearing in the net delta. No extra inference or gradients, one small scalar host transfer per enabled epoch, O(number of weights) previous snapshots. A historical first six-epoch GPU pilot verified the then-current fields and identical observed learning trajectories; it is not acceptance of current corrected-input instrumentation, and a precise overhead estimate needs separately approved repeats. Do not infer convergence or activate early stopping solely from unchanged weights.

The sample and gradient flags are invocation-specific: a resumed model does not inherit enabled observation from the saved training configuration. Opt in again explicitly for a new warm-start training run; inference remains uninstrumented.

## Optional component-gradient telemetry

`--gradient-sample-interval N` (default 0, BPTT only) measures the first
actual optimization batch of epoch 1, multiples of N and the final scheduled
epoch. For input/recurrent/output master tensors, it records coefficient-weighted
classification, L1 and L2 gradient norms, actual total norm, pairwise cosine
similarities and the residual of the component sum versus normal backward.
Frozen matrices, undefined zero-norm cosines and unsampled epochs are missing.
Zero-weight or disconnected terms on trainable matrices are zero. Up to three
extra backward traversals; original optimizer gradient remains authoritative.
See the [complete gradient reference](gradient_diagnostics.md) for all field
definitions, costs and interpretation. Raw gradient norms are not Adamax
update magnitudes.

## Timing, identities and artifacts

| Field / artifact | Scope |
|---|---|
| timing_epoch_seconds | Host elapsed epoch core through checkpoint selection; excludes subsequent journal/callback/progress/log bookkeeping |
| timing_optimization_seconds | Batch-loop elapsed time, including loading and existing synchronization |
| timing_batch_mean_seconds / timing_batch_median_seconds / timing_batch_count | Batch interval summary, first interval includes iterator startup |
| timing_train_evaluation_seconds | Optional fixed-weight train pass; zero when skipped |
| timing_validation_seconds | Validation phase; zero without validation |
| repetition_timing_NNN.json | Setup, training call, selected-model evaluation and finalization elapsed times; no test outcomes in sidecar |
| condition_results.json | Controlled scheduler status, physical device, worker duration and validation objective |
| scheduler_timing.json | New controlled scheduler wall time and completion status |

These are host wall-clock measurements, not CUDA kernel timings. Worker/epoch sums are not parallel makespan. Historical logs provide approximate epoch intervals when available; epoch 1 is not reconstructed. Use timing_source and timing_sources, not a null value or guessed duration. Selected-model evaluation duration includes the final train/validation/test evaluation work without exposing test scores. See the [timing contract](research_export_schema.md#timing-semantics) for precise boundaries.

Every new repetition stores epoch_metrics_rep_NNN.jsonl (one flushed, strict-JSON record per completed epoch, no test data), final braille_reading_rsnn_*_rep_*.npz and repetition timing sidecar. Full histories remain available with heavyweight artifact saving disabled. Final NPZ and local HPO summaries can contain held-out test diagnostics; portable research exports include only training/validation allowlisted metrics and metadata. No final test scores are used by the scientific analyzer. A live journal may have a partial final line; treat corrupt complete records as issues, not observations.

Metadata records score_type, class_labels, classification_window_steps, loss_objective_version, evaluation_metric, coefficient values, aggregation rules, train_eval_interval, completed epoch count and first/last best epoch (where applicable). New runtime provenance records actual executing repository commit/dirty status, GPU model, split/repetition seeds when known, dataset_identifier and split_fingerprint. Current dataset_identifier is sha256 of the encoded file. preprocessing_identifier binds the realized feature/class mapping, binning and source encoding semantics. The ordered-source-membership-v2 split fingerprint binds dataset content, class order and ordered train/validation encoded source rows; no test membership is persisted. Historical stat-v1 identifiers (basename/size/mtime) and filtered-membership-v1 fingerprints retain their distinct meanings. Benchmark orchestration also records the actual file SHA-256. Do not infer unavailable historical provenance from the exporter or current hardware.

### Historical compatibility

| Version | Important semantics |
|---|---|
| Older/unversioned | Do not assume objective, quantizer, selection rule or accuracy aggregation; acc_test may be ambiguous |
| v2 | Normalized BPTT L2 and early diagnostic schema; older train accuracy aggregation |
| v3 | Full training-set accuracy at epoch end; existing multiclass pilot format; no measured epoch/worker-grid timing sidecars in that historical pilot |
| v4 | Online sample-mean expected acc_train, sparse fixed-weight history, epoch journals, measured phase times; historical mean-of-batch-means loss and optional weight telemetry fields |
| v5 | Sample-weighted actual native batch objective and components; explicit legacy means, corrected content/ordered-split provenance, precision/RNG/connectivity metadata and topology-eligible weight telemetry; optional research observations are additive |

Version 4 was extended additively, so check actual field presence, not merely the version number. Do not compare training accuracy curves across incompatible aggregation definitions. Do not equate older quantizer grids with the current symmetric rule. Unknown fields remain unknown. The portable ZIP has its own independent export_schema_version (currently 1); a schema-v1 export may contain v3, v4 or v5 training metrics.


Current provenance and weight telemetry v3 topology semantics follow the accepted main contracts in [model conventions](rsnn_model_conventions.md) and [export schema](research_export_schema.md). Historical v4 records keep their original definitions, identifiers and checks; v5 and v2 are not retrospective conversions. Integration acceptance is pending the exact gates in the [integration tracker](rsnn_research_integration_plan.md).
