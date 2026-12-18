# Sparse BPTT component-gradient diagnostics

**Integration status:** Current main-based implementation is opt-in and awaits the
consolidated exact CPU/CUDA acceptance gates in [the integration tracker](rsnn_research_integration_plan.md).
The dated GPU verification and proposed grids below concern the historical
research source and input semantics, not the corrected main-based implementation.
They do not authorize a new experiment or establish corrected-input equivalence.

Opt-in research instrumentation for determining how classification and hidden-spike
penalties contribute to the raw master-weight gradient. See the [metrics
reference](RSNN_METRICS.md) for the objective and [research
guide](RSNN_RESEARCH_GUIDE.md) for controlled experiments.

## Enable and scope

`--gradient-sample-interval N` is a nonnegative integer, default **0** (off).
With N > 0, measure the first actual shuffled optimization batch in epoch 1,
epochs divisible by N, and the final scheduled epoch. A coincident rule
samples only once. If a legacy run stops early, the planned final epoch may
never occur. The controlled runner disables early stopping. For example, 30
epochs with N=5 samples epochs 1, 5, 10, 15, 20, 25, 30. The sample is not a
fixed independent diagnostic dataset, and does not estimate the full epoch
gradient. The same seed and unchanged training data order enable paired
comparisons; batches across epochs can contain different examples.

Supported in ordinary BPTT training and controlled grids. The shared HPO
backend accepts a programmatic override; the learning-rate HPO launcher
does not expose it and HPO defaults stay off. Reject enabled e-prop or
inference-only runs. The manual e-prop update is not the gradient of the
BPTT objective. No test/validation sample is used for this measurement.

## What is measured

For each trainable input, recurrent and output master matrix W, use the
same forward graph and pre-update batch as the normal optimizer step:

```text
g_cls = grad_W(classification_loss)
g_1   = grad_W(reg_spikes * hidden_L1)
g_2   = grad_W(reg_neurons * normalized_hidden_L2)
g     = W.grad from the original total-loss backward
```

The components are already coefficient-weighted and use the exact BPTT
objective, including its surrogate gradient and straight-through weight
quantization where enabled. They are gradients with respect to floating-point
master weights, not finite differences on the quantized grid. The diagnostic
does not change weights, .grad, optimizer state, forward passes or RNG:
autograd.grad computes separate detached component tensors with retain_graph=True
before the original loss.backward(), then scalar summaries compare the
components with actual .grad before Adamax.step(). No replacement of .grad
with a sum of measured components. CPU and real-GPU trajectory checks are
required evidence of noninterference; do not assume hardware-wide determinism.

Each matrix prefix `gradient_{input,recurrent,output}_` has the following
eight scalar fields.

| Suffix | Definition |
|---|---|
| classification_l2_norm | Euclidean norm of g_cls |
| l1_l2_norm | Euclidean norm of weighted g_1 |
| l2_l2_norm | Euclidean norm of weighted g_2 |
| total_l2_norm | Euclidean norm of actual total-loss backward gradient g |
| classification_l1_cosine | dot(g_cls,g_1) / (norm(g_cls) norm(g_1)) |
| classification_l2_cosine | dot(g_cls,g_2) / (norm(g_cls) norm(g_2)) |
| l1_l2_cosine | dot(g_1,g_2) / (norm(g_1) norm(g_2)) |
| sum_residual_l2_norm | norm(g_cls + g_1 + g_2 - g) |

Norms/dot products are computed in float64 on the detached component values;
the original differentiation still uses the model dtype. Cosines are in
[-1,1] and are missing when either norm is zero. Frozen matrices have missing
values, not zero. A disconnected loss term has zero gradient on a trainable
matrix; in particular, hidden penalties have no path to the readout weights.
Zero coefficient terms skip their extra backward traversal and record zero
norm on trainable matrices. A missing total gradient or nonfinite measured
gradient fails rather than inventing a value. The sum residual is a numerical
diagnostic, not required to be bitwise zero: separate backward traversals
can accumulate in a different floating-point order.

Additional per-epoch scalar fields:

| Field | Definition |
|---|---|
| gradient_sampled | Boolean mask when instrumentation is enabled |
| gradient_batch_index | One-based actual batch index (1 in this design) |
| gradient_batch_size | Actual sample count (can be less than configured batch size) |
| gradient_measurement_seconds | Host elapsed extra component-gradient calls plus post-backward scalar reduction/transfer; 0 on skipped epochs |

Skipped epochs have null/NaN norms, cosines, residual and batch fields, not
zero values. Disabled runs do not emit gradient histories. The optional
provenance field gradient_sample_interval records the cadence. Timing includes
a scalar host transfer and may include asynchronous GPU work from the normal
backward; it is not isolated CUDA kernel time. It is included in existing
optimization, batch and epoch-core durations, not an additional duration to
add to them.

## Computational and storage cost

Up to three additional backward traversals of a single existing graph at
each sampled epoch (fewer with zero/disconnected terms). Retaining the
graph for these calls and keeping component tensors until normal backward
can raise peak allocated memory. The extra detached gradient tensors use
O(W) storage, up to three copies of trainable weights plus reduction
temporaries; graph/activation memory is model and sequence dependent. No
full gradient arrays are persisted. Twenty-eight scalar fields per
enabled epoch (including mask, sample information and duration) are small
relative to sample-score histories. Real-workstation wall time and peak
memory overhead must be checked before using it for high-concurrency runs.
Do not reset CUDA peak memory statistics in the instrument, since that
could interfere with other profiling.

## Export and interpretation

The aggregate research ZIP retains schema v1 and its original member set.
New scalar fields are explicitly allowlisted in epochs.jsonl and stored in
the ordinary epoch journal/NPZ histories. The strict controlled analyzer
checks sampling masks, norms and cosine missingness for accepted exact
full-budget repetitions and exposes the sampled epoch values in curves.csv
plus coverage and measurement-time summaries in summary.json. It does not
change validation ranking. Older archives have no gradient fields.

To inspect gradients, compare each matrix's component norms on the same
sampled batch; a ratio norm(g_2)/norm(g_cls) is undefined when classification
norm is zero. Cosine near +1 indicates alignment, near -1 opposition,
near 0 orthogonality. Large opposing components can cancel; report total
norm and sum residual as well. Norms are not additive shares of the total,
and raw gradient magnitudes are not the magnitude of the Adamax update
(which depends on adaptive state and learning rate). Avoid comparing norms
between different-size matrices without accounting for parameter count.
Compare across paired seeds and epochs, retaining the sampling mask; do not
interpolate a missing gradient as zero. A scalar loss dominated by L2 is
not evidence of L2-dominated gradient or optimizer update.

## Verification plan before the next scientific grid

The approved first GPU smoke uses clean CI-verified revision `adace03b0d57b472691f4dad3548258ea2370dbd` ([Health Check 48753804490](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/48753804490)). Two sequential arms: GPU1, one worker, six epochs each, seed/split 42, G H I J K L, 12 hidden, batch 128, 8-bit, LR .07944159, L1 .0015, L2 .01 and fixed training evaluation interval 0. Both arms enable validation samples and weight telemetry; only gradient interval changes (0 vs 2, sampled epochs 1,2,4,6). This supersedes the earlier moderate-LR interval-3 proposal and checks the combined instrumentation intended for the next scientific grid.

Export and strictly analyze both aggregate ZIPs and both validation sample companions. Compare exact matched learning metrics and per-sample scores, weight telemetry, component residuals, skipped masks, measured phase times and sampled GPU memory/utilization/temperature. The nvidia-smi total memory samples include background workloads and are not allocator peak measurements. Record the input dataset SHA-256 and ensure it is unchanged. One sequential pair establishes functionality and a preliminary timing observation, not a precise causal overhead. No new workstation execution by the assistant. The user approved the smoke, not a larger grid or changes to defaults.


## Accuracy and spike efficiency context

Both existing terms penalize hidden spikes only: L1 charges each spike equally at the count level, while L2 increases the charge with each neuron's batch-mean count. The latter is not a squared total-network penalty. Small measured L1 weight-gradient norms at one setting motivate a controlled L1 dose/ablation study, not removal without evidence. The scientific endpoint is accuracy versus total hidden-plus-output emitted spikes, not gradient dominance. See the [joint regularization and efficiency research plan](rsnn_efficiency_research_plan.md) for proposed factorial controls, objective variants and selection rules.

## First full-budget GPU verification — 2026-12-11

The workstation operator extended the approved smoke to 30 epochs per arm (60 epochs total), with the same settings above. All 16 first-batch gradient measurements, 7,200 validation sample observations and exact aggregate histories verified; learning metrics, individual sample scores and weight-change telemetry were exactly identical off/on. Component sum residual was at most 8.92e-13 absolute and 3.48e-15 relative to the actual gradient norm. This does not establish bitwise GPU weight equality.

Scheduler wall time was 1100.83 s off vs 1331.88 s on (+20.99%). Mean measured extra-gradient instrumentation duration was 8.52 s/sample, 136.36 s total; this is included in optimization timing, not an additional duration to add. Nonsampled epochs also slowed, so the wall-time difference is not a precise causal estimate. Both arms had sampled peak total GPU memory of 1249 MiB (one-second nvidia-smi sampling); transient allocator peaks and multiworker costs remain unmeasured.

The scalar final L2 loss share was 84.1%, but sampled L2/classification gradient norm ratios were .535 input and .523 recurrent at epoch 30. Across 16 sampled batches the median ratios were .468 and .320, with both exceeding 1 at epochs 10 and 12. Classification/L2 cosine was negative on 10/16 and 11/16 batches respectively. The hidden penalties had exactly zero gradient on the output matrix. These are one-seed, first-batch observations, not full-epoch gradient estimates or Adamax update decompositions. See the [dated research evidence](rsnn_research_followup_plan.md#r08-completed-30-epoch-matched-gpu-study--2026-12-11-1110-cet).

For the next matched scientific grid, interval 5 (seven sampled batches in 30 epochs) is a provisional cost/coverage compromise; keep the instrumentation opt-in. Repeat or benchmark allocator memory and concurrency if resource precision matters. No global default changes.
