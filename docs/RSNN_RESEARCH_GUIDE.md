# Reproducible RSNN research workflow

This is the user-facing guide for designing, monitoring, exporting and interpreting controlled RSNN experiments and performance benchmarks. It describes the implemented pipeline, not a required choice of hyperparameters. For ordinary training, installation and the NNI launcher, start with the [README](../README.md). For exact variable definitions, see the [metrics reference](RSNN_METRICS.md); for the portable archive contract, see [research export schema](research_export_schema.md). The [development tracker](rsnn_metric_diagnostics_plan.md) and [follow-up tracker](rsnn_research_followup_plan.md) preserve dated decisions and evidence, rather than serving as current CLI references.

**Integration gate:** examples are documentation/preview commands, not
authorization to run a new campaign. Current main-based implementation uses
corrected data mapping, v5 loss aggregation, v2 sample identity and the CI01
PyTorch 2.13.0 pin. All dated worked examples and pilot/benchmark results
below describe historical input/source identities. Do not launch experiments
until the [integration gates](rsnn_research_integration_plan.md) and separate
experiment approval are satisfied. CI02 is out of scope.

## 1. Design the scientific comparison

State the question before running training. For example: does increasing normalized hidden-neuron L2 improve validation accuracy while reducing hidden spikes at higher learning rates? Hold architecture, learning algorithm, quantization, encoded data, class order, split, L1, epoch budget and evaluation mode fixed. Change the factors explicitly. Use multiple independent training seeds paired across conditions, and keep the data split fixed for the initial comparison.

A fixed data split controls membership variation, but multiple initialization seeds on one split are not independent dataset replicates. Use additional prespecified splits or an external evaluation for stronger generalization claims. Avoid using held-out test results to choose coefficients, epochs or models. Reserve final test evaluation for a frozen design; local training artifacts may contain test diagnostics, but the research export intentionally does not.

Record the Git commit, clean/dirty status, dataset identifier and split fingerprint where available. Hardware differences and background workloads can confound results. For a strict paired comparison, repeat conditions on the same GPU model or balance device assignments explicitly. Numeric GPU indices are not proof of hardware equivalence across machines.

### Accuracy and spike efficiency as joint research objectives

For a deployable network, maximize expected validation accuracy and minimize total emitted hidden-plus-output spikes per sample, not the regularized loss or hidden spikes per neuron alone. Use a validation-only Pareto frontier, and agree any accuracy tolerance or spike budget before confirmatory training. The current L1/L2 terms both act on hidden spikes, with different aggregation order; see the [efficiency research plan](rsnn_efficiency_research_plan.md) for the source audit, recalculated pilot totals, proposed joint factorial and separate objective-structure comparisons. The runner supports an explicit `--reg-spikes-grid` factorial crossed with LR and L2 (or the original scalar `--reg-spikes`). The offline analyzer reports paired single-factor contrasts, total emitted spikes and complete-grid Pareto/tolerance results. Checkpoint selection remains last-max-accuracy; efficiency-aware checkpoint retention is deferred to confirmatory training. The example below remains the historical pilot design, not the newly proposed experiment.

### Example: six classes, learning rate × L2

From a clean checkout containing the research tools, activate the project's Python environment and use an absolute encoded dataset path:

```bash
ROOT="$PWD"
DATA="$ROOT/data/100Hz/mechanoreceptor_encoded.pkl"
test -f "$DATA"
python scripts/run_controlled_rsnn_experiment.py \
    --encoded-data "$DATA" --letters G H I J K L \
    --learning-rates 0.00191660247 0.01 0.07944159 \
    --reg-neurons 0 0.001 0.01 --reg-spikes 0.0015 \
    --epochs 30 --seeds 42 43 44 --split-seed 42 \
    --nb-hidden 12 --batch-size 128 --quantize-weights 8 \
    --train-eval-interval 5 --gpu-slots 0:4 1:2 \
    --threads-per-job 2 --dry-run
```

This example creates nine planned conditions, three repetitions per condition, and 810 total training epochs. It uses expected validation accuracy, BPTT, no early stopping, and the normalized L2 objective. L2=0 is **not** absence of regularization: L1 remains .0015. These values reproduce the design of the December 2026 pilot, not its historical schema-v3 training behavior or a guaranteed optimum.

Inspect the printed plan, check available GPU resources with `nvidia-smi`, and remove `--dry-run` only when ready to launch. On a single GPU use `--gpu-indices 0 --trials-per-gpu 1`; for CPU-only runs use `--cpu` in place of GPU flags. Use `--help` for current options. The controlled runner uses one process per condition; all repetitions for that condition execute sequentially on its assigned device. Multiple conditions can run in parallel. Each worker sees one GPU. Slot counts are capacity limits, not GPU memory reservations. Respect an inherited CUDA device mask; numeric indices use PCI bus order by default.

For ordinary training use `scripts/braille_reading_rsnn.py` with `--validation --evaluation-metric expected_accuracy` for expected-accuracy selection. Ordinary and controlled runs default to `--train-eval-interval 5`; HPO defaults to 0. The learning-rate NNI launcher defaults to legacy accuracy unless expected accuracy is explicitly requested. Do not equate its historical binary search space with the multiclass grid. See [README HPO instructions](../README.md#learning-rate-hpo-nni).

## 2. Run and monitor without changing the executing code

For long workstation experiments, use a dedicated terminal or tmux session (`tmux new -s rsnn_research`, detach Ctrl+B then D, reattach `tmux attach -t rsnn_research`). The runner prints the new absolute results path. Use that exact path rather than assuming the newest directory is the intended run.

In a second terminal, set RUN to that directory. The monitor needs NumPy, not PyTorch, NNI or a GPU. It is read-only. When training is active, including queued conditions, **do not pull, switch branches, edit source files, or change the dataset in the executing checkout**. Fetching Git objects alone is safe; use a different pinned worktree for newer analysis tools.

```bash
ROOT="$PWD"
RUN="$ROOT/results/controlled_rsnn_YOUR_RUN_ID"
watch -n 10 python "$ROOT/scripts/monitor_controlled_rsnn.py" "$RUN"
```

The example RUN must be replaced with the actual directory. Ctrl+C stops watch, not training. Interpret the table as follows:

| Column | Meaning |
|---|---|
| Trial / GPU | Condition identity and assigned physical device index |
| Status | QUEUED, RUNNING, SUCCEEDED, FAILED or CANCELED |
| Epochs | Observed completed epochs across repetitions / planned condition budget |
| s/batch | Recent median batch interval, including host and data loading effects |
| s/epoch | Recent median epoch duration, measured when available or estimated from logs |
| Val % | Latest observed configured validation accuracy, not the condition objective |
| ETA min | Estimated remaining minutes for the condition at the recent epoch rate, not full scheduler makespan |

The display uses minutes; the existing exported field `remaining_hours_at_current_rate` retains hours for compatibility. ETA is unavailable for queued conditions without a rate, and does not include all setup/finalization/queue overhead. A fixed rolling observation window can understate current throughput during startup or after the last epoch. Inspect the final grid timing for actual end-to-end throughput. A single nvidia-smi snapshot is not a continuous utilization measurement.

If a newer monitor is needed, obtain it from a reviewed Git revision without changing the training checkout:

```bash
git fetch origin
# Set TOOL_SHA to a reviewed commit containing all required tools.
TOOL_SHA=$(git rev-parse origin/main)
TOOLS=$(mktemp -d /tmp/rsnn_tools.XXXXXX)
git worktree add --detach "$TOOLS" "$TOOL_SHA"
watch -n 10 python "$TOOLS/scripts/monitor_controlled_rsnn.py" "$RUN"
```

Use a reviewed feature revision instead of main if the tools have not yet been merged. Check that the selected revision contains the scripts you need. Keep absolute RUN and TOOLS paths in each terminal; shell variables are not automatically transferred between terminals/tmux sessions.

## 3. Export portable evidence and run offline analysis

Use the monitor and analyzer from the same reviewed revision (set TOOLS to the repository root or isolated worktree):

```bash
TOOLS="${TOOLS:-$ROOT}"
STAMP=$(date +%Y%m%d_%H%M%S)
ZIP="/tmp/rsnn_research_$STAMP.zip"
OUT="/tmp/rsnn_analysis_$STAMP"

python "$TOOLS/scripts/monitor_controlled_rsnn.py" "$RUN" --research-zip "$ZIP" &&
python "$TOOLS/scripts/analyze_controlled_rsnn.py" "$ZIP" --output "$OUT" &&
zip -j "${OUT}.zip" "$OUT"/*.csv "$OUT"/summary.json
```

Choose new paths; the tools refuse to overwrite existing outputs. For a running experiment add `--allow-incomplete` to the analyzer only. This yields preliminary statistics for complete exact repetitions without an overall grid ranking. Never interpret incomplete data as a final ranking. The live export is a best-effort snapshot across workers, not an atomic transaction. Use a final archive after all workers finish. Keep the original ZIP as the canonical input; the analysis ZIP is a derived view. Both can be analyzed on a CPU-only machine with the appropriate Python environment.

The strict controlled-grid analyzer is intended for schema-v1 research ZIPs from the controlled expected-accuracy BPTT runner, with the required class/loss diagnostics. It checks hashes, identity uniqueness, coverage, metric semantics, per-class weighted accuracy and loss decomposition. It does not accept arbitrary ordinary-training or legacy NNI ZIPs as controlled grids. For NNI training HPO use `scripts/analyze_training_hpo.py --experiment-id YOUR_NNI_ID` or `--snapshot PATH_TO_SNAPSHOT.zip` (see README). For ordinary runs and general HPO folders the monitor's research export supports available historical artifacts, with explicit missingness; there is no universal final-grid analyzer for every artifact type.

The monitor also supports `--output NEW_DIRECTORY --plots` for live/offline CSVs and figures (Matplotlib needed). Its `paired_l2_comparisons.csv` compares each L2 arm against L2=0 at the same learning rate. The stricter archive analyzer has the following outputs:

| Output | How to use it |
|---|---|
| summary.json | Check complete_grid, exact/planned repetition counts, issues, timing coverage, loss residual, ranking and limitations |
| conditions.csv | Condition means, sample SD, min/max, observation counts, complete-condition flag and objective |
| repetitions.csv | One row per accepted repetition: seed, GPU, first and last maximum epochs, selected and final metrics |
| per_class.csv | One row per class/seed/condition/phase (selected or final), class count, expected accuracy and available margins/NLL |
| paired_contrasts.csv | Same-LR L2 or same-L2 LR differences, matched seed lists, individual deltas, mean/SD/range, cross-GPU or unknown pairs |
| curves.csv | Exact accepted epoch curves for scalar metrics |

The raw export includes more fields than the derived CSVs (e.g. all timing fields, telemetry, metadata and class vectors). Use epochs.jsonl when additional variables are needed. Do not use a rounded-log estimate in place of an exact diagnostic. Check the per-field metric_sources, exact_conflict and missing_metrics flags. Empty CSV fields/JSON null/NPZ NaN mean unavailable, not zero. Preserve the experiment root basename and scope; merge repeated snapshots by epoch_id, not by concatenating rows. Exact conflicts require investigation. See the [archive schema](research_export_schema.md).

### Optional validation-sample diagnostics

For investigations of persistent difficult examples, add `--validation-samples`
to a controlled expected-accuracy grid. Do not enable by default for HPO:
sample JSON serialization/storage overhead is additional, even though no
extra inference is performed. Keep the aggregate ZIP unchanged and generate
a separate linked companion after a complete controlled BPTT run:

```bash
SAMPLES="/tmp/rsnn_samples_$STAMP.zip"
SAMPLE_OUT="/tmp/rsnn_sample_analysis_$STAMP"
python "$TOOLS/scripts/analyze_validation_samples.py" export "$RUN" "$ZIP" --output "$SAMPLES"
python "$TOOLS/scripts/analyze_validation_samples.py" analyze "$ZIP" "$SAMPLES" --output "$SAMPLE_OUT"
```

The analyzer checks every sample epoch against its exact aggregate record,
then emits per-repetition persistence, selected/final scores and margins,
fractional expected confusion by class pair, and cross-seed sample summaries.
Compare v2 encoded source-row IDs only within the same dataset, preprocessing and split identity; historical v1 filtered indices are separate. All-zero and
incorrect-only ties retain their fractional expected mass. The initial
companion tool requires complete opt-in controlled grids, not legacy or
partial runs. See the [companion schema](validation_sample_schema.md).

## 4. Interpret scientific results

Work in this order.

1. **Validate coverage and comparability.** Confirm all planned conditions succeeded, exact full budgets, same class order, score type, objective version, split and seed identity. Check per-class counts and that total training loss equals the sum of its weighted components. Historical records may not prove revision/split identity: report that limitation.
2. **Rank by the prespecified validation objective.** For each seed select the last epoch with maximum configured validation accuracy; average those maxima over seeds. Also report final-epoch accuracy, first-best epoch and seed variability. Mean of maxima is not the maximum of the mean learning curve. Values in archives are fractions; multiply by 100 for percentages and differences by 100 for percentage points. Do not use the test score or the last monitor Val % to rank.
3. **Compare matched effects.** At fixed LR compare L2 coefficients within each paired seed, then compare the effect across LRs. A reversal suggests an interaction. The CSV's comparison-minus-reference deltas retain sign; lower NLL/activity is usually preferable, higher accuracy usually preferable. Show individual seed deltas and GPU mismatches. Descriptive SD with three seeds is not a statistical significance test or an independent-data confidence interval.
4. **Examine learning curves.** Plot validation accuracy, NLL, activity and margins by epoch, including seed-specific trajectories. Report transient regressions, first/last best epoch and selected-final gaps. Low early accuracy, a plateau or unchanged effective weights is not sufficient evidence to stop a trial; validate stopping policies separately on complete learning curves.
5. **Examine class separation.** Compare per-class accuracy, counts, mean/median margins and lower-tail margins (p10/p25), NLL, ties and output silence. A high overall mean margin may be driven by one easy class. Correct-vs-strongest-incorrect score is the relevant winning margin; mean incorrect score alone can conceal a strong competitor. Aggregated metrics cannot identify the exact confusion pair or which samples repeatedly fail; use the opt-in sample companion for those questions. Discrete confusion matrices and expected accuracy describe different quantities. Do not select hyperparameters using held-out test confusion matrices.
6. **Examine accuracy/activity tradeoffs.** Compare selected checkpoints consistently, or final epochs consistently. Plot accuracy against hidden spikes per sample per neuron and identify observed nondominated configurations (no other condition is at least as accurate and at most as active, with one strict improvement). This is a grid-dependent Pareto comparison, not proof of optimality or direct energy consumption.
7. **Interpret the loss components separately.** A larger weighted L2 term may dominate the scalar loss without dominating gradients. Use classification NLL rather than total training loss for cross-coefficient comparisons; gradient-component analysis is now opt-in via `--gradient-sample-interval N` for new BPTT runs; older histories cannot reconstruct it. See [gradient diagnostics](gradient_diagnostics.md) for sparse sampling, alignment and cost limitations. Hidden activity is full-sequence count, while classification scores use the configured output window.
8. **Plan the next experiment before launching.** Replicate important findings on matched hardware; add conditions near interesting boundaries, or more seeds/splits. Keep research objectives distinct from runtime benchmarks. Do not infer universal hyperparameter defaults from a small pilot.

### Worked interpretation: December 2026 pilot

The complete six-class pilot used three paired seeds and a 30-epoch budget. At LR=.07944159 the mean selected validation accuracies for L2=0/.001/.01 were 65.56%/76.20%/79.91%; mean final hidden activity was 87.66/37.32/11.77 spikes per neuron per sample. The strong-L2 arm gave the best observed mean accuracy and lowest activity, but ran on a different GPU than the zero/moderate-L2 arms. Moderate L2 improved all three seed maxima over zero L2 on the same GPU; strong L2 did not improve every seed. At low LR strong L2 instead lowered mean best accuracy. This motivates replication and a narrower follow-up, not a universal prescription. Three seeds share one validation split. See the [dated analysis](rsnn_research_followup_plan.md#final-scientific-pilot--2026-12-10-1533-cet) for details. The pilot used schema v3, so newer lower-tail, weight and phase timing measurements were not retroactively reconstructed.

## 5. Benchmark computational performance separately

The benchmark planner is non-executing. The orchestration script is explicitly gated and currently designed for the six-class pilot configuration described above (single-condition LR .01/L2 .001 for cadence, the same nine-cell LR/L2 grid for concurrency, GPU indices 0 and 1). It validates arm parameters against the completed pilot. It is not a general-purpose scheduler for arbitrary custom grids.

Use a completed controlled pilot and a clean, pinned worktree with the new instrumentation. The original pilot must have all successful conditions and scheduler completion evidence. For legacy schema v3 without scheduler_timing.json, the orchestrator checks final ranking, exact full histories, coverage and objective agreement; it does not invent old wall timing. A modern run without scheduler timing is rejected. The orchestration preflight checks an exact Git HEAD and a clean worktree, so do not edit the runner in place to bypass a missing artifact. Use the same encoded data file and an environment with PyTorch/CUDA and nvidia-smi.

```bash
ROOT="$PWD"
PILOT="$ROOT/results/controlled_rsnn_YOUR_RUN_ID"
# Choose the exact reviewed, CI-verified revision containing the benchmark tools.
git fetch origin
BENCH_SHA=$(git rev-parse origin/main)
WORKTREE=$(mktemp -d /tmp/rsnn_benchmark.XXXXXX)
git worktree add --detach "$WORKTREE" "$BENCH_SHA"
cd "$WORKTREE"

PLAN="/tmp/rsnn_benchmark_plan_$(date +%Y%m%d_%H%M%S).json"
python scripts/plan_rsnn_benchmarks.py --output "$PLAN"
OUT="/tmp/rsnn_benchmarks_$(date +%Y%m%d_%H%M%S)"

python scripts/run_rsnn_benchmarks.py "$PLAN" \
    --pilot-run "$PILOT" --expected-commit "$BENCH_SHA" \
    --output "$OUT" --stage cadence
```

Replace the example PILOT path; choose a feature commit if the tools are not in main yet. Preview is read-only and launches nothing. Check GPU availability with nvidia-smi, confirm no competing training jobs, then rerun the last command with `--execute` in a dedicated tmux session. The orchestrator uses the pilot's original absolute encoded dataset path; it records a content SHA-256, verifies file size/mtime between arms and checks the executing revision. Do not update the worktree until all arms finish. It does not reserve GPUs or prevent outside processes from starting.

| Stage | Arms | Default budget (one seed) |
|---|---|---:|
| cadence | Interval 0, 1, 5, plus interval 0 with weight telemetry; one worker on GPU1 | 24 epochs |
| concurrency | 1+1, 2+2, 4+2 workers, identical nine-cell workload, interval 0 | 162 epochs |
| concurrency --include-5-3 | Adds 5+3 workers | 216 epochs total |
| all --include-5-3 | All eight arms sequentially | 240 epochs total |

To launch concurrency after the cadence study, reuse the pinned worktree, PILOT, BENCH_SHA and PLAN variables; choose a fresh OUT and `--stage concurrency` (optionally `--include-5-3`). Preview again before `--execute`. Use `--rounds 2` for repeated arms with reversed second-round order. A single six-epoch round is a timing pilot, not full-length equivalence evidence. On other hardware, adapt the plan only after checking actual GPU IDs and compatibility constraints.

While benchmarking, observe nvidia-smi, the orchestration terminal, and the status CSV. Each arm writes a scheduler.log with the actual controlled result path. To follow the current grid with the familiar table, in a second terminal with the same Python environment set WORKTREE to the absolute benchmark worktree:

```bash
export WORKTREE
watch -n 10 'run=$(ls -dt "$WORKTREE"/results/controlled_rsnn_*/ 2>/dev/null | head -1); if [ -n "$run" ]; then python "$WORKTREE/scripts/monitor_controlled_rsnn.py" "$run"; else echo "No run yet"; fi'
```

Set WORKTREE explicitly in the monitoring terminal if it was not inherited. Use this newest-directory shortcut only when that dedicated worktree contains no unrelated concurrent runs; during transitions it may show the preceding completed arm. Watch and tail -f keep waiting even after training finishes. Ctrl+C exits monitoring. Ctrl+C in the **orchestration** terminal instead stops the current scheduler and later arms; normal SIGTERM also requests cleanup. Do not use SIGKILL unless unavoidable.

### Interpret benchmark outputs

Each arm has a local scheduler log, GPU samples and standardized research ZIP. The orchestrator creates benchmark_results.csv/json, benchmark_summary.json, benchmark_manifest.json and benchmark_report.zip. The portable report excludes raw logs, weights, traces and test outcomes; GPU process samples can contain local process names/PIDs, so review before public sharing. Check summary status and planned/completed arms before comparison. A partial failure report is useful for diagnosing the blocker, not for ranking complete throughput.

- Full-grid throughput = completed epochs × 60 / scheduler wall seconds. This includes scheduling, worker setup, final evaluation and artifact overhead. Compare identical workloads; do not sum overlapping worker durations as elapsed wall time.
- Phase durations and batch times are elapsed host times, not synchronized GPU kernel timings. Compare optimization, fixed train evaluation, validation and epoch core separately. Final selected-model evaluation is not disabled by interval 0. See the [timing contract](research_export_schema.md#timing-semantics).
- Compare cadence/telemetry trajectories at identical seed, split, revision and device. An exact match on six epochs is evidence for that configuration, not a guarantee of bitwise determinism on all hardware or long training runs.
- Compare telemetry against interval 0, not interval 1. Measure overhead using repeated/interleaved arms; an apparently faster instrumented run may reflect runtime variability.
- For concurrency choose the greatest measured aggregate throughput that is thermally and operationally sustainable, not the maximum worker count or VRAM occupancy. Inspect device assignment, per-worker slowdown, utilization/power/temperature samples, CPU load and background jobs. The nine-condition short grid includes tail/queue effects and may not represent a larger HPO workload. Repeat close results and rebenchmark when architecture, dataset, software, device or workload changes.

The first real-GPU timing pilot (one seed, GPU1, six epochs) measured 261.1 s at interval 0 vs 365.1 s at interval 1 (28.5% less wall time); interval 5 took 282.1 s. The four cadence/telemetry arms had exactly matching recorded validation and training-loss curves. Telemetry was faster in this single round, but the optimization phase was also faster, so its overhead is not established precisely. These are workstation-specific results, not promised speedups. Keep the current HPO default 0 and research default 5. The concurrency investigation remains separate from scientific model selection.

### Worked concurrency benchmark (December 2026)

On the A6000 + Quadro RTX 6000 workstation, a complete matched nine-condition workload (six epochs per condition, seed 42, train-eval interval 0) produced:

| Slots | Aggregate epochs/min | Mean epoch core s | Wall min |
|---|---:|---:|---:|
| 1+1 | 2.596 | 37.09 | 20.80 |
| 2+2 | 3.683 | 49.68 | 14.66 |
| 4+2 | 4.185 | 61.03 | 12.90 |
| 5+3 | 4.362 | 76.92 | 12.38 |

All 216 epochs were exact and all four arms had identical recorded training loss and validation accuracy at matched condition/epoch, including conditions assigned to different GPUs. Higher concurrency improved total throughput while slowing individual trials. 5+3 was fastest in this round, but only 4.24% faster in aggregate throughput than 4+2. The latter is a reasonable provisional operating choice, not a universal scheduler default. Peak GPU0 temperature reached 84 C in both higher-concurrency arms, and VRAM remained well below capacity. No thermal throttling or energy conclusion is established by these sampled observations. Repeat close comparisons if selecting permanent defaults; longer HPO jobs may behave differently. See the [dated results](rsnn_research_followup_plan.md#completed-gpu-concurrency-benchmark--2026-12-11-0949-cet).

## 6. Reproducibility checklist

Before reporting a result, retain the original plan, exact training revision and environment, dataset/split metadata, class order, paired seeds and GPU assignment. Preserve the validation-only research archive and analysis outputs; label all preliminary snapshots. Include the evaluation metric, objective version, aggregation and checkpoint selection rule in figures/tables. Record missing measurements and confounds. Preserve the benchmark report separately. Do not publish private paths, raw data or test artifacts inadvertently.

For maintainers: see the [developer guide](DEVELOPER_GUIDE.md) for invariants and regression tests. The dated tracker records work in progress, including proposed per-sample/gradient instrumentation and separate early-stopping research.
