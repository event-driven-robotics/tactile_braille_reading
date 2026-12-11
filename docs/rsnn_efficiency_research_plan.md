# Accuracy and spike efficiency: regularization research plan

Status (2026-12-11): R07A initial 12-cell grid is running; user approved expanding the unchanged objective to a weekend 120-cell LR x L1 x L2 campaign. Continuation launch is not yet confirmed. R07B alternative objectives remain proposals. The research goal is a final
network with the highest feasible classification accuracy and the fewest
emitted spikes. Neither loss magnitude nor hidden spikes per neuron alone is
the final deployment objective. This design supersedes the earlier L2-only
R07 proposal; the approved campaign is specified below. No change to training behavior.
See the [tracker](rsnn_research_followup_plan.md), [metrics reference](RSNN_METRICS.md)
and [gradient diagnostics](gradient_diagnostics.md).

## 1. Audit of the current objective

Source: [hidden_spike_regularizers and BPTT training loop at the reviewed revision](https://github.com/event-driven-robotics/tactile_braille_reading/blob/7d7e73798ac8244db2dd4fd3b4cdc671229e950b/utils/train_snn.py).
For B samples, H hidden neurons, and n[i,h] spikes over the full sequence:

```text
mu[h] = mean_i n[i,h]
R_L1  = mean_h mu[h] = sum_i,h n[i,h] / (B*H)
R_L2  = mean_h mu[h]^2
L     = classification_NLL + lambda1*R_L1 + lambda2*R_L2
lambda1 = reg_spikes
lambda2 = reg_neurons
```

These are activity regularizers, not weight L1/L2 norms. Both operate only on
hidden spikes. Neither directly charges output spikes or external inputs.
L1 is an additive per-spike charge: at fixed H it is proportional to the
mean total hidden spikes per sample. L2 is squared *per-neuron batch mean*
activity, averaged across neurons, NOT squared total network activity, and
NOT the mean of per-example squared spike counts. Its normalization precedes
the square (objective bptt_batch_mean_l2_v2). Do not use legacy unnormalized
L2 coefficients as if equivalent.

Let mu_bar = mean_h mu[h]. Then R_L2 = mu_bar^2 + Var_h(mu[h]) (population
variance). At fixed aggregate activity this term favors a more even
distribution of mean counts. For two neurons with mean counts (10,0) and
(5,5), L1=5 in both cases; L2=50 and 25 respectively. This may limit runaway
neurons but may discourage useful sparse specialization. Whether that
matters for accuracy/efficiency must be tested. It is not a hard per-neuron
spike limit, nor does it enforce low activity on every individual sample.

At the differentiable spike-count level:
d(lambda1*R_L1)/dn[i,h] = lambda1/(B*H);
d(lambda2*R_L2)/dn[i,h] = 2*lambda2*mu[h]/(B*H).
At mu[h]=10 and lambda1=.0015, lambda2=.01, the second is 133.3 times the
first. This local derivative ratio is NOT a ratio of weight-gradient norms
or of Adamax updates. Backpropagation, surrogate derivatives, recurrent
paths and cancellation matter.

## 2. Existing evidence, re-evaluated for total spikes

Reopened the user's final controlled pilot archive
rsnn_research_final_20261210_153300.zip: verified all five payload hashes,
810 epochs and 27 repetitions. All recorded score types are output_spike_count
with classification_window_steps=0 (full sequence). From exact validation
metrics derive the mean hidden total H*validation_hidden_spikes_mean and
mean readout total validation_score_correct_mean +
validation_score_incorrect_total_mean. The sum is mean spikes emitted by the
hidden and output layers per validation sample (external encoded inputs
excluded). Arithmetic is sample-weighted within a repetition and equally
weighted across the three training seeds. Do not equate this to energy.

High-LR (.07944159), L1=.0015, 12 hidden, 6 output, 8-bit, three seeds, one
split, 30 epochs. Selected = last maximum expected validation accuracy
per seed; final = scheduled epoch 30. Values below rounded for readability.

| L2 | Selected accuracy % | Selected hidden total | Selected output total | Selected total | Final accuracy % | Final hidden total | Final output total | Final total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 65.56 | 1027.51 | 1038.34 | 2065.84 | 60.51 | 1051.88 | 1054.88 | 2106.76 |
| .001 | 76.20 | 450.90 | 350.24 | 801.14 | 74.81 | 447.80 | 352.75 | 800.54 |
| .01 | 79.91 | 148.76 | 104.11 | 252.86 | 79.17 | 141.23 | 100.60 | 241.83 |

Strong L2 reduces mean final emitted spikes by 88.52% versus L2=0 and
improves mean final accuracy by 18.66 percentage points. At L2=.01, output
spikes still account for about 41.6% of the final total. Across all nine
pilot cells, .07944159/.01 is the observed mean accuracy/total-spike Pareto
optimum at selected and final epochs. This is descriptive: GPU assignment
differs for the strongest cell, only three seeds share one validation
split, and L1 never varied. L2=0 here is NOT a fully unregularized control.

Reopened the on/research.zip gradient smoke nested archive, verified its
payload hashes. Across 16 first batches of seed 42 at high LR/L2, median
weighted L1/classification weight-gradient norm ratios are .001189 input
and .001122 recurrent; L2/classification .468309 and .319732 respectively.
Both hidden penalties have no direct gradient path to output weights.
A weak measured L1 contribution at this operating point does not prove that
L1=0 is harmless or that larger L1 is ineffective. The proposed L1 levels
below are a logarithmic dose exploration, not a prediction of learning
behavior at new coefficients.

## 3. Define deployment-relevant validation metrics before training

For each sample, count actual emitted spikes over the entire simulation:
S_hidden = sum hidden neuron spike counts; S_output = sum readout counts;
S_total = S_hidden + S_output. Primary paired objectives: maximize expected
validation accuracy A; minimize mean S_total. Report hidden/output totals
separately, per-neuron counts, total-spike median/p90/p95, per-class and
correctness-stratified spike distributions, NLL, lower margin percentiles,
ties and silent outputs, and mean/worst-class expected accuracy. A silent
output can receive fractional expected correctness; do not reward silence
without reporting it. Preserve tie semantics and selected/final distinctions.

For existing full-window BPTT archives, derive S_hidden and S_output from
exact aggregates as above, and sample totals from hidden_spikes_mean*H
plus sum(scores). Validate consistency with aggregate values. For a delayed
classification window, score sum only represents windowed output spikes;
for e-prop, scores are summed membrane softmax, not spike counts. Neither
can be treated as full-sequence emitted spikes. Capture explicit detached
full-sequence output counts if needed; otherwise report unavailable, not
zero. Compare total spikes, not just per-neuron means, when H changes.
Averages do not describe imbalance: propose opt-in detached per-neuron
mean counts and activity dispersion, plus per-sample hidden/output counts,
with tests and overhead check before enabling. No new forwards required
in principle for BPTT counts from existing traces. No new instrumentation
implemented by this document.

External tactile input events are fixed in the initial comparison; record
them separately when comparing encodings. For hardware deployment also
estimate synaptic events using layer-specific fan-out, including input
events, and separately measure latency, memory, and actual energy on the
target hardware. Spike count is the stated primary efficiency proxy,
not measured energy or identical per-spike cost. Avoid treating training
wall time or GPU power as neuromorphic inference energy.

## 4. R07A: initial joint coefficient experiment, current objective

Use the current BPTT loss unchanged; hold LR=.07944159 fixed initially.
A 4 x 3 factorial is more informative than another L2-only sweep because it
estimates interactions and contains both isolated penalties and a genuine
unregularized control.

| lambda1 (reg_spikes) | lambda2=0 | lambda2=.003 | lambda2=.01 |
|---:|---|---|---|
| 0 | Neither | L2 only | L2 only |
| .0015 | Existing L1-only reference | Current L1 + intermediate L2 | Prior best configuration |
| .015 | L1 only, 10x reference | Combined | Combined |
| .15 | L1 only, 100x reference | Combined | Combined |

12 conditions x seeds 42,43,44 x 30 epochs = 1,080 epochs; interval-5
gradient samples at 1,5,10,15,20,25,30 = 252 sampled batches. All use
G H I J K L, 12 hidden, 8-bit STE, batch128, split42, same dataset bytes and
clean revision, train-eval interval 0, validation sample and weight
telemetry enabled. No early stopping. Coefficients .015 and .15 test
whether a substantially larger linear penalty matters given its tiny
observed weighted gradient at .0015. Not tuned optima; high doses may
degrade accuracy or lead to silence. The .003 L2 level bridges prior .001
and .01. If needed, add .001 and .02 in the targeted follow-up rather than
running a large Cartesian grid immediately.

Use one physical GPU/model for all conditions (or explicitly balanced
device replication in a later design). Keep concurrency/background
workloads comparable; preflight combined-instrumentation memory/throughput
before increasing slots. Prior 4+2 benchmark used heterogeneous hardware
and no gradient instrumentation; do not assume it applies. At the observed
single GPU1 baseline 1.635 epochs/min, 1,080 epochs is about 11 hours before
extra gradient cost (252*8.52 s about 36 minutes of direct instrument time).
This is an illustrative serial extrapolation, not a runtime guarantee.
Can stage workload in complete L1 rows while keeping full matched seeds;
do not rank incomplete factorial cells or selectively stop poor-looking
runs. User may choose a smaller pilot before this full design.

Implementation: use the explicit `--reg-spikes-grid 0 .0015 .015 .15`
option, mutually exclusive with the legacy scalar `--reg-spikes`. It
crosses L1 with the existing LR/L2 lists and records L1 per condition,
not as a fixed parameter. The worker's objective is unchanged. The
aggregate exporter retains the original schema-v1 members and adds
per-condition and per-epoch reg_spikes only for joint grids, cross-checking
actual coefficient metadata and parameters. The analyzer distinguishes
all three factors, computes paired contrasts varying only one factor
at a time, and reports total emitted spikes and Pareto/tolerance results
for complete grids. The sample companion is unchanged; analysis adds
per-sample totals and sample_spike_summary.csv with selected/final means,
p50/p90/p95 by class and expected-correctness category. No new training
loss or checkpoint rule. Historical scalar-L1 plans remain supported.

For this exploratory grid retain existing last-max-validation checkpoint
selection and save_artifacts_for=none. We are choosing a coefficient
region, not a deployable checkpoint yet. A final efficiency-aware
checkpoint and weight retention protocol will be designed before
confirmatory training, not introduced in this grid. The 0/1/2 pp
tolerance tables are descriptive only; no accuracy sacrifice is approved.

### Historical output penalty (documented, not enabled)

The [pre-normalization training source](https://github.com/event-driven-robotics/tactile_braille_reading/blob/cb206777c81069aa14e540af39dacf9a9c52f0e1/utils/train_snn.py)
contains both commented-out readout penalties:

```python
# reg_loss += params['reg_spikes']*torch.mean(torch.sum(spk_rec_readout, 1))
# reg_loss += params['reg_neurons'] * \
#     torch.mean(torch.sum(torch.sum(spk_rec_readout, dim=0), dim=0)**2)
```

The latter is old sum-before-square L2, not batch-normalized. Adding
separately averaged hidden/readout L1 terms would charge each spike
1/H or 1/C respectively, rather than equal cost per emitted spike.
Keep both output loss terms disabled for R07A. Include output spikes
in the validation efficiency metric from the existing full-window scores.
R07B can compare a properly normalized full-network objective or
independent readout coefficient, with separate controls and versioning.

### R07A-W: approved weekend expansion (2026-12-11)

The user approved a roughly 48-hour research budget and full three-factor
coverage instead of the smaller proposed supplementary LR/L2 grid. Leave
the running initial R07A scheduler and its checkout untouched. No new
objective, output regularization, early stopping, checkpoint policy,
architecture, quantization or dataset change.

| Factor | Exact levels |
|---|---|
| Learning rate | .01, .03, .05, .07944159, .12, .20 |
| L1 (reg_spikes) | 0, .0015, .015, .15 |
| L2 (reg_neurons) | 0, .001, .003, .01, .02 |

Primary design: 120 unique cells, 3 seeds per cell, 30 epochs per seed.
Same fixed split42, letters G H I J K L, 12 hidden, batch128, 8-bit,
BPTT normalized L2 v2, expected validation accuracy, train-eval interval0,
sample and weight telemetry on, first-batch gradients at 1/5/10/15/20/25/30.
The current running grid uses GPU0 A6000 with four workers, not the
originally proposed GPU1 single slot. Reuse its results rather than
restarting. GPU1 Quadro RTX6000 uses three workers, subject to resource
availability. Execution pin remains CI-passed
ff4983476b1799848d6b364a040701c598e3a4bb; recorded dataset SHA-256 must equal
2d55f8bf03043c4f07fd9f16e0631e3b1c0394f3aff800335fb5b6c84a5116c7.

| Lane/stage | GPU | Cells | Seeds | Repetitions | Epochs |
|---|---|---:|---|---:|---:|
| Existing R07A (running) | 0:4 | 12 | 42,43,44 | 36 | 1080 |
| gpu0_missing_l2, LR=.07944159, L2=.001/.02 | 0:4 | 8 | 42,43 | 16 | 480 |
| gpu0_remaining_grid, five other LR levels | 0:4 | 100 | 42,43 | 200 | 6000 |
| gpu1_full_grid, all six LR levels | 1:3 | 120 | 44 | 120 | 3600 |
| Total (including original run) | | 120 unique | | 372 | 11160 |

Primary seeds42/43 are always on GPU0; seed44 is always on GPU1 in the
primary analysis. The 12 existing GPU0 seed44 repetitions are additional
hardware bridges, never a fourth independent seed. Primary budget 360
repetitions/10800 epochs; bridge budget 12/360; combined 2604 gradient
measurements and expected 1339200 validation observations at 120 per epoch.
Seed/GPU association confounds their main effects; paired comparisons
within a seed use the same GPU model. Bridge cells test portability
locally, not equivalence over the entire landscape. Compare bridge curves
and selected/final accuracy, activity, losses, gradient/weight diagnostics
separately. Do not mix primary and bridge rows when aggregating.

Operator-local wrapper proposed in chat: /tmp/rsnn_weekend_20261211/run_lane.sh,
with isolated worktrees, GPU1 full lane immediately if free; GPU0 continuation
waits for successful completion of the existing scheduler (12h wait limit),
then runs missing L2 and remaining grid sequentially. If the smaller
supplementary grid was already started, GPU1 must wait for it; it is not
part of the primary campaign budget. Each stage checks plan counts, clean
pin and dataset hash, captures GPU resource samples, exports aggregate
and sample companion archives and runs their analyzers. On scheduler failure,
retain partial evidence and stop the lane; investigate rather than silently
dropping cells. Wrapper not executed or verified by assistant; launch and
completion require operator confirmation. Local scripts and results are not
committed to the repository. Preserve all stage archives separately.

At the 12:54 monitor snapshot (212/1080 epochs, 3.10 epochs/min), remaining
GPU0 work was 7348 epochs (~39.5h at observed throughput; ~47.1h at 2.6).
GPU1's 3600 epochs at hypothetical 2–2.5/min take 24–30h. These exclude
stage/export overhead and scheduling tails; seven-worker contention and
GPU1 gradient concurrency not benchmarked. 48h is a planning target, not
an enforced cutoff or guarantee. Respect shared-workstation availability;
Isaac Sim remains on GPU0 and its performance under load is unquantified.
Do not start competing schedulers on occupied devices or modify the
running checkout. Preserve data and reports if timing exceeds the target.

### Interim R07A evidence (12:56 CET, 2026-12-11)

Reopened user-provided research.zip, run
controlled_rsnn_20261211_114536_744235_1580662, export
2026-12-11T11:56:29.847816Z. All five payload hashes match, 217/1080
unique observed epochs, four exact full-budget seed42 repetitions,
97 partial seed43 epochs, 50 sampled gradients, no export issues.
Verified factor coefficients and gradient cadence for all observed rows;
clean execution pin above, A6000, identical split fingerprint and
stat-based dataset identity, full-window output spike counts. Dataset
bytes/hash not independently verified from this snapshot; sample
companion absent. Mean observed epoch duration 76.384s.

| L1 | L2 | Seed42 best accuracy % | Seed42 final accuracy % | Seed42 final total spikes/sample |
|---:|---:|---:|---:|---:|
| 0 | 0 | 53.89 | 42.50 | 4935.14 |
| 0 | .003 | 86.25 | 82.50 | 481.58 |
| 0 | .01 | 87.64 | 87.08 | 248.60 |
| .0015 | 0 | 56.81 | 56.81 | 4505.44 |

For L1=.0015 alone versus neither, matched epochs (30 seed42, 23 seed43):
mean accuracy differences +.147/+.200 pp; relative reduction of
mean total spikes 2.30/3.62% (ratio of trajectory means, not mean of
epoch-wise relative reductions, which is 2.13/3.23%). Fewer spikes in
28/30 and 16/23 epochs. Final shared-epoch reductions 8.71/14.14%.
Median sampled weighted L1/classification gradient norm ratios input/
recurrent are 2.242/1.779% for seed42 and .045/.064% for partial seed43.
This suggests weak, seed-dependent L1 at the historical coefficient,
not that L1 is unnecessary. At matched epoch23 across both seeds,
accuracy/total spikes for neither, L2-only .003, L2-only .01, L1-only
.0015 are 52.33%/2687.34, 73.26%/577.57, 71.28%/260.39,
55.21%/2598.58. These are exploratory partial results, no complete
three-seed cell and no larger L1 values yet. No final ranking or
checkpoint decision; no test outcomes used.

### Cross-archive analysis acceptance gate (not yet implemented)

Validate each archive with its existing strict analyzer, verify companion
SHA links and exact epoch/sample coverage. Join by canonical experiment/
trial/repetition/epoch identities while mapping factors from explicit
LR/L1/L2 metadata, never trial ID alone; maintain a separate semantic
key (factor triple, seed, GPU role), validate exact planned membership,
dataset hash/identifier, split fingerprint, actual coefficients, clean
revision, objective/window, fixed settings and 30-epoch completion.
Reconcile overlapping snapshots without double counting; reject
conflicting exact values and unexpected duplicates. Prefer primary
seed44 on GPU1 even if the GPU0 bridge scores better. Never fill missing
primary rows with bridges or select only successful-looking cells.
Publish missing/failed cells explicitly, only calculate full-grid rankings
when all planned primary repetitions are valid. For exploratory partial
analysis clearly identify complete matched blocks and avoid full-grid claims.
Report selected/final accuracy/spike landscapes, 3-factor paired contrasts
and interactions (including L1 x L2 at each LR), per-seed uncertainty,
worst-class and sample efficiency tails, NLL/margins/ties/silence, sparse
gradient alignment/weight movement, 0/1/2pp sensitivity and global Pareto.
Do not concatenate precomputed per-stage ranks or treat epochs/samples
as independent training replicates. Report bridge differences separately.
One split remains a limitation. R07B and final efficiency-aware checkpoint
retention still deferred until coefficient evidence is reviewed.

## 5. R07B: distinguish regularizer structure from coefficient size

If the current joint sweep leaves an accuracy/spike trade-off or suggests
activity concentration matters, compare alternative objectives in a
separate, versioned experiment. Hold architecture, data, seeds and
optimization budget fixed. Suggested candidates (not implemented):

- Linear full-network emitted-spike penalty: mean_i S_total[i], optionally
  divided by one fixed reference scale S_ref across all architectures.
  Layer-specific weights are only appropriate with a justified hardware
  cost model; otherwise every emitted spike has equal cost.
- Global hidden quadratic: (mean_i S_hidden[i]/H)^2 at fixed H. This is
  mu_bar^2 and removes the current L2's across-neuron variance term.
  Compare this to mean_h mu[h]^2 to isolate aggregation order. A genuine
  network-wide quadratic may instead include output spikes:
  (mean_i S_total[i]/S_ref)^2.
- Per-example global quadratic: mean_i (S_total[i]/S_ref)^2, if reducing
  extreme-spike samples is desirable. This also penalizes sample-to-sample
  variation and is not the same as squaring the batch mean.
- A soft per-neuron cap, mean_h max(0,mu[h]-tau)^2, only if excessive
  neuron activity is a distinct constraint; no mandatory firing target.
  Do not force quiet neurons to fire merely to equalize activity.

Do not relabel an unchanged penalty as a new objective. Coefficients cannot
be compared numerically across different normalizations; pilot a small
coefficient range (using raw loss/gradient magnitudes as guidance, not
as the success criterion), match accuracy/activity ranges where possible
and compare frontiers. Retain the current objective version and baseline;
new objective variants require new explicit IDs, unit tests (aggregation
order, batch size, output inclusion and gradients), regression/export
validation and noninterference checks. No change to e-prop or its manual
update implied.

## 6. Accuracy/efficiency selection and final confirmation

Compute the Pareto frontier on paired-seed condition summaries: A higher
is better, S_total lower is better. A dominates B if A is no worse on
both and strictly better on at least one. Report the full frontier,
per-seed pairs, uncertainty and worst-class performance; three seeds on
one split are descriptive. Do not optimize the total regularized loss
across coefficients, or minimize spike count with no accuracy constraint.
Start by comparing the current last-max-accuracy selected checkpoint and
final scheduled epoch; report both, not independently favorable
accuracy and spike values from different epochs.

For choosing a deployable network, agree an accuracy requirement before
final confirmation. Suggested sensitivity analysis: lowest total spikes
among conditions within 0, 1 and 2 absolute percentage points of the
best mean validation accuracy, while reporting per-class safeguards and
seed variation; no accuracy sacrifice is approved yet. If a hardware
spike budget exists, also report highest accuracy under that budget.
Choose a primary constraint/tie rule before confirmatory training; don't
choose it after seeing held-out test results.

Existing controlled selection is last maximum expected validation accuracy
per seed and the runner sets save_artifacts_for=none. Epoch-level metrics
are not deployable weights. To choose an efficiency-aware checkpoint,
specify and test a separate validation-only rule (e.g. minimum S_total
among epochs meeting a preregistered accuracy floor, then higher accuracy,
then latest epoch). Persist actual chosen weights independently of raw
traces, or reproducibly rerun and verify the selected epoch/metrics.
No checkpoint policy is changed here. Agree an architecture/quantization
sweep only after identifying promising coefficient regions; optimize
total emitted spikes across hidden sizes, not per-neuron rates. Reassess
LR interaction, encoding and regularization schedules in separate stages.

Confirm shortlisted settings with additional matched seeds and prespecified
data splits or an external holdout. Keep held-out test results out of
coefficient/epoch/architecture selection; evaluate the frozen final
configuration once according to the final evaluation protocol. No claim
of a globally optimal network based on the six-class one-split pilot.
