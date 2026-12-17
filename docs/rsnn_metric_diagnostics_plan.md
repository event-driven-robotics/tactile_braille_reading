# RSNN learning and evaluation development plan

**Status:** D1/D3–D7 baseline CI passed; D8 and controlled runner implemented, new CI verification pending.  
**Baseline:** main at `cb206777c81069aa14e540af39dacf9a9c52f0e1` (includes offline HPO analysis).  
**Development branch:** `feature/rsnn-metric-diagnostics`.  
**Updated:** 2026-12-10.

## Goal and constraints

Develop scientifically interpretable, robust training and model selection for tactile Braille RSNNs (BPTT, Frenkel/Bellec e-prop, quantized and unquantized). Multiclass classification is the normal use case; binary G/H is a focused corner case. All mathematical definitions and implementations must support arbitrary class counts C >= 2. Test with 3+ classes, including noncontiguous tied winners, ties that exclude the true class, and unequal class frequencies; binary tests supplement, not replace, multiclass tests.

Prioritize scientific correctness and clean APIs/naming over backward compatibility. Keep historical artifacts distinguishable from new experiments; do not silently reinterpret them. Make intentional changes to the optimization objective explicit and versioned. Test data must never select epochs, repetitions, hyperparameters or stopping decisions. Early stopping redesign remains a separate workstream; do not merge without approval.

The previous NNI experiment `tvm4lyk7` is stopped (user confirmation). Its completed outcomes can inform choices, but keep the historical configuration/results intact. No new experiment launch without agreement.

## Progress tracker

| ID | Priority | Status | Work item | Acceptance criteria |
|---|---|---|---|---|
| D0 | P0 | Done | Verify baseline and isolate branch | Branch contains latest main and offline analysis |
| D1 | P0 | Done (baseline CI passed) | Normalize hidden-neuron L2 penalty by batch before squaring | Invariant to duplication of batch, correct value/gradient, L1 unchanged; document changed coefficient meaning |
| D2 | P0 | Snapshot analyzed; final export pending | Analyze completed HPO snapshot | Validate coverage, seeds, objective; quantify delayed learning, ties hypotheses, loss plateaus; identify representative learning rates; no test-based analysis |
| D3 | P0 | Done (baseline CI passed) | Separate loss components | Named NLL, raw and weighted regularizers, train/validation histories; correct weighting and gradient tests |
| D4 | P1 | Done (baseline CI passed) | Shared classification scores and diagnostics | Correct windows, multiclass margins, tie fractions, output silence, hidden activity; e-prop readout explicitly non-spiking |
| D5 | P1 | Done (baseline CI passed) | Expected accuracy and RNG isolation | Sample-weighted exact ties, no draw for selection; discrete predictions separately; deterministic tests for fixed scores |
| D6 | P1 | Done (baseline CI passed) | Validation-only selection and HPO integration | Best validation epoch and mean-of-repetition maxima; final epoch without validation; no test access during selection; consistent NNI reports |
| D7 | P1 | Done (baseline CI passed) | Persist metric schema and update offline analysis | Per-repetition NPZ/JSON, variable-length histories, score/metric/objective metadata, lightweight artifact modes; historical input identified |
| D8 | P2 | Baseline CI passed; cadence follow-up D11 | Review training accuracy cost and API naming | Prefer online pre-update statistics and end-of-epoch evaluation when justified; no full-dataset evaluation per update in new workflow; isolate RNG effects and document changes |
| D9 | P1 | Scheduler baseline CI passed; follow-up CI pending | Full regression and documentation | CPU suite, BPTT/e-prop/STE, numerical validity, RNG, model selection, persistence, offline analysis; review PR |
| D10 | P2 | Six-class grid running | Controlled full-budget follow-up | Agree settings after D2 and D9; investigate regularization coefficient calibration, margins, tie noise, delayed learning |

Update status to Done only when implementation and evidence satisfy acceptance criteria. Record commit hashes and test commands/results below.

## D1: regularization design (approved change)

For hidden spike tensor z[B,T,H], define n[i,h] = sum_t z[i,t,h].
- L1 raw = mean over samples and hidden neurons of n[i,h] (unchanged).
- Old L2 raw = mean_h (sum_i n[i,h])^2.
- New L2 raw = mean_h (mean_i n[i,h])^2.
- Total BPTT loss = classification NLL + lambda_1 * L1 raw + lambda_2 * L2 raw.

Normalize by actual batch size **before squaring**. For a fixed batch the new L2 equals the old L2 divided by B^2, so the existing numeric coefficient has a different effective strength. At B=128 the ratio is 1/16384. Do not silently multiply the coefficient to restore the previous strength; calibrate it empirically. The penalty remains a square of the mean spike count (not the mean of per-sample squared counts), and uses the full hidden sequence. No BPTT regularizer is added to e-prop. Time normalization is a separate scientific choice, not part of this fix.

## D2: experiment evidence

Historical experiment ID: tvm4lyk7. Previous snapshot observations: delayed learning, repeated ln(C) loss, identical seeded accuracy curves and possible tie-sampling inflation. These are hypotheses, not diagnoses; the old total loss cannot be decomposed without recorded components. Inspect the final export and distinguish old versus normalized L2 objectives. The binary chance level is 1/2 only for this experiment; in general all-tied expected accuracy is 1/C. Compare class frequencies and per-class performance for multiclass experiments.

## D3–D7: metric definitions and selection

For scores s[i,c] (sum of output spikes for BPTT, sum of membrane softmax probabilities for e-prop), use the same classification window as prediction, including delayed_output. NLL = mean_i (logsumexp_c(s[i,c]) - s[i,y_i]). E-prop NLL is a monitoring quantity, not its manual gradient objective.

For each sample: correct score = s[i,y_i]; strongest competitor = max_{c != y_i} s[i,c]; margin = correct score minus strongest competitor. Track mean and exact median margin, sign fractions, mean correct and strongest incorrect scores, fraction with multiple max-score winners, silent output fraction (BPTT only), and hidden spikes per sample per neuron over the full sequence. Consider macro/per-class accuracy and margins when class counts are imbalanced; use explicit weighting and never silently substitute macro for micro accuracy.

Expected correctness = 1/k if the true class is in the set of k exact maximum-score winners, else 0. Mean across samples; no sampling needed. Works for any C >= 2. Preserve random and deterministic discrete prediction policies independently of expected accuracy; label confusion matrices accordingly. Expected accuracy is the recommended future HPO metric, explicitly configured initially. Keep legacy default as approved until deliberately changing default in a documented decision; no obligation to preserve unnecessary interfaces.

Enable diagnostics by default. Distinguish online pre-update training diagnostics from existing full-dataset post-update training accuracy. Use sample-weighted validation loss and diagnostics; initially retain batch-average training loss aggregation for exact decomposition, revisit sample weighting explicitly. Weighted BPTT regularizer terms are zero for e-prop; raw terms not applicable. Use descriptive names and versioned schema. Record selected epoch, first maximum epoch, completed epochs, score type, evaluation mode, loss-objective version, and selected vs final metrics. Last equally good epoch remains the approved tie policy initially. HPO objective = mean across repetitions of maximum validation accuracy. No-validation workflow uses final epoch; expected training mode initially requires validation. Do not change early stopping algorithm in this workstream.

## Evidence and decision log

- 2026-12-10: User approved design, confirmed experiment stopped, requested immediate L2 normalization, relaxed backward-compatibility constraints, and clarified multiclass-first design.
- 2026-12-10: verified baseline and created development branch from current main. No merge or experiment launch.


## Implementation and snapshot update (2026-12-10)

- D1: batch-mean L2 implemented, with raw and weighted values tracked separately. Existing coefficients deliberately unchanged; retuning remains necessary.
- D3–D4: shared detached multiclass collector; optimization loss components and per-epoch online/validation diagnostic histories; macro and per-class expected accuracy, class counts, margins, silence, incorrect activity and score-softmax entropy. E-prop monitoring NLL is explicitly distinct from its gradient algorithm.
- D5: opt-in `--evaluation-metric expected_accuracy` with uniform exact ties, no winner draw for validation selection, isolated RNG for evaluation, separate discrete prediction reports. Legacy selection remains the default. Expected mode requires validation and disables the old early-stop policy until reviewed.
- D6: no-validation runs retain the final completed epoch; training accuracy selects artifacts across repetitions. Test cannot select epochs or repetitions. Validation HPO objective remains mean of repetition maxima.
- D7: schema-v2 NPZ histories and JSON best/final-epoch diagnostics, class order and objective metadata; offline HPO analysis recognizes fractional expected accuracy, historical artifacts, and optional new diagnostics. Variable-length histories are padded only for visualization.
- D8: existing repeated full-training-set accuracy evaluation is unchanged; optimization of that cost remains a separate milestone.
- D9: unit and integration regression tests added for normalized regularization, multiclass diagnostics, delayed output, tie/RNG behavior, HPO persistence, BPTT and both e-prop modes. Full checkout/CI verification remains pending; do not mark implemented milestones Done until passing evidence is recorded.

### Historical snapshot evidence

Source: user-provided `hpo_lr_20261209_153622_422592_3885273_snapshot_20261210_093523(2).zip`, experiment `tvm4lyk7`. This is a snapshot, not necessarily the final stopped-experiment export: 76 SUCCEEDED and 8 RUNNING at export. All 76 completed trial objectives agree with the mean of the three maximum validation accuracies, covering 228 full repetitions and 6840 epochs. No test metrics were used.

| Quantity | Observed |
|---|---:|
| Mean best validation accuracy | 66.0746% |
| Mean validation accuracy across epochs | 49.9890% |
| Mean final validation accuracy | 48.8925% |
| Final total loss within 1e-6 of ln(2) | 136 / 228 |
| Epochs within 1e-6 of ln(2) | 3934 / 6840 |
| Distinct validation curves, seed 42 | 35 / 76 |
| Distinct validation curves, seed 43 | 54 / 76 |
| Distinct validation curves, seed 44 | 1 / 76 |

The delayed-learning repetition DMPKz (LR 0.00191660247, seed 42) first exceeds 50% validation accuracy at epoch 25 and reaches 60% at epoch 28; the historical total loss falls from 37615.11 at epoch 1 to 2249.68 at epoch 24 and 648.54 at epoch 30. Old loss components are unavailable, so no attribution is possible. The best observed trial objective was 73.33% at LR 0.07944159; it is not evidence that this LR is optimal for the corrected objective.

If the validation split contains 40 samples, independent uniform binary guessing over 30 epochs yields an expected maximum of 66.0148%, close to the observed 66.0746%. Sample count and independence are assumptions; this null comparison is not proof of silent outputs or ties. Seed 44's identical trajectories and the plateau prevalence justify tracking ties, activity, and expected accuracy. Multiclass experiments must use the appropriate 1/C baseline and per-class diagnostics. Final experiment export still needed for complete analysis.

No training experiments launched, no merge into main. Regression commands: `python -m pytest scripts/tests/test_hidden_spike_regularizers.py scripts/tests/test_classification_metrics.py scripts/tests/test_analyze_training_hpo.py scripts/tests/test_nni_training_hpo.py -q`; then `python -m pytest scripts/tests`.


## D8/D10 update — 2026-12-10

CI Health Check for PR #12 head `bb5b9ed0dd630cc0d040c9fde30c1111218b9a11` completed successfully (verified via GitHub). D1 and D3–D7 passed the baseline regression suite. New changes require a fresh CI check.

- D8: one full training-set evaluation per epoch (instead of M full evaluations for M optimization batches), followed by one validation evaluation. Training-set forward count changes from M + M² to 2M, excluding validation. Actual speedup must be benchmarked.
- Batch progress is sample-weighted pre-update expected accuracy, obtained directly from the existing scores, without winner draws. The same per-sample expected correctness is reused by the collector. No additional forward pass is introduced.
- `acc_train` now records the configured metric for fixed end-of-epoch weights. `train_epoch_*` diagnostics accompany existing `train_online_*` and `validation_*` metrics. Schema v3 distinguishes training-accuracy aggregation from v2; normalized L2 objective stays v2. Historical training curves must not be compared without identifying aggregation.
- Training-evaluation RNG is forked (CPU and active CUDA device), including legacy tie draws and DataLoader seeds. Optimization loss no longer samples winners; debug output uses deterministic argmax for illustration and reports all classes. Legacy validation evaluation still has its original RNG behavior. Expected mode isolates validation RNG. Seeded trajectories may differ from earlier runs.
- The legacy early-stop rule now sees end-of-epoch training accuracy, but its threshold policy is unchanged. Expected-mode experiments keep it disabled until the separate redesign.
- Regression tests now exercise two epochs with multiple and unequal batches, count exactly one training and one validation evaluation per epoch across BPTT, quantized BPTT and both e-prop variants, and check the new persisted histories.

### D10: prespecified multiclass pilot (runner implemented)

Use `scripts/run_controlled_rsnn_experiment.py`. Example class order G H I J K L (user may substitute the real class set). The primary case is multiclass, not G/H. Candidate hidden size 12 for six classes is a design choice, not a proven optimum. Retain fixed network size for all conditions.

| Factor | Proposed settings |
|---|---|
| Learning rate | 0.00191660247, 0.01, 0.07944159 |
| Normalized L2 | 0, 0.001, 0.01 |
| L1 | 0.0015 (fixed; L2=0 is not a no-regularization arm) |
| Seeds | 42, 43, 44; fixed split seed 42 |
| Training | BPTT; 8-bit STE; 30 epochs; batch size 128; early stopping disabled |
| Selection | Mean across seed maxima of expected validation accuracy |
| Budget | 9 conditions x 3 seeds x 30 epochs = 810 epochs |

The two nonround LRs come from the earlier historical G/H snapshot; they are not presumed optimal after the corrected objective or for multiclass. Use the fixed factorial design to assess LR/L2 interaction and paired seed behavior. The runner writes its plan, condition outcomes and validation ranking, and reuses the HPO training pipeline for full histories. No test metrics enter the ranking. Execute sequentially on a chosen GPU; no NNI service needed. First dry-run, then optionally a short smoke grid, then full grid after CI. Compare validation NLL, margins, tie/silence rates, per-class results and hidden activity, not solely the accuracy ranking.

No new workstation experiment has been launched in this session. Final export of tvm4lyk7 remains pending; the 09:35 snapshot is sufficient to motivate this pilot but not to claim full historical coverage. New CI has not yet been verified.

## D10 scheduling update — 2026-12-10

The workstation reports RTX A6000 (48 GiB nominal) and Quadro RTX 6000 (24 GiB nominal), 24 physical CPU cores / 48 logical CPUs, and 487 GiB available RAM. Isaac Sim is active on GPU 0; leave headroom and do not interrupt it. Added independent subprocess scheduling: `--gpu-indices 0 1 --trials-per-gpu 2` or `--gpu-slots 0:4 1:2`, with default two CPU numerical threads per job. Each condition retains all paired seeds and a single GPU assignment. Slots are dynamically refilled; device, PID, duration, status and worker logs are recorded. An incomplete grid exits nonzero and does not produce a final ranking. Start with four concurrent conditions, then benchmark six (4+2) and optionally eight (5+3) if GPU memory, throughput, and simulator performance permit. VRAM headroom is not proof of compute headroom. The scheduler does not automatically benchmark or reserve VRAM. GPU-model effects can confound cross-condition comparisons; retain assignment metadata and rerun matched conditions on the same hardware if necessary. New scheduling tests added; workstation benchmark and CI verification pending. No experiments launched remotely.


## Monitoring and performance follow-up — 2026-12-10

Primary six-class grid launched by user: `controlled_rsnn_20261210_112212_827979_545064` (schema v3, 4+2 GPU slots, 810 epochs). At 11:34:49, 44/810 epochs completed. Both GPUs reported 100% utilization; workers used approximately 1.24 GiB VRAM each. A6000 at 84 C target, Quadro at 74 C; 11:36:01 snapshot showed no active power/thermal slowdown. Counters are cumulative. Keep the active grid unchanged, including queued jobs: updating the source checkout would cause queued workers to use different code. Use a detached analysis worktree.

| ID | Priority | Status | Work item |
|---|---|---|---|
| D11 | P1 | Implemented; CI pending | Configurable fixed-weight training evaluation: research default 5, HPO default 0; online expected accuracy every epoch |
| D12 | P0 | Implemented; CI pending | Incremental per-epoch JSONL, loss/accuracy/activity/timing histories |
| D13 | P0 | Implemented; CI pending | Read-only live monitor, CSV/JSON export, diagnostic plots for old and new artifacts |
| D14 | P2 | Instrumentation implemented; benchmark pending | Full-grid wall time and rolling GPU throughput; compare matched concurrency after active grid |
| D15 | P1 | Deferred to separate agent | Early-stopping redesign; no new stop rule or replay policy in this PR |

Schema v4: acc_train is sample-weighted online expected accuracy. Fixed-weight train_epoch_accuracy and train_epoch_* are separate, with train_epoch_evaluated and NaN/null for skipped epochs. Positive interval evaluates at its multiples and final scheduled epoch; interval 0 disables full-training evaluation during optimization. Final selected-model evaluation unchanged. Legacy early stopping requires interval 1; keep disabled for expected-accuracy training. Validation cadence and objective unchanged. Epoch journals flush each record and contain no test metrics. Timing includes optimization/batch/validation/training-evaluation wall-clock durations, not isolated GPU kernel times.

Current run must finish on its original revision (scheduler baseline `7d5af29b814c49e1ca14168156220e1c0796e394`, Health Check succeeded). New monitor can read its logs and completed NPZs without changing that revision. Full diagnostic values for old incomplete repetitions cannot be reconstructed. Benchmark current versus future cadence only on matched configurations. All new code remains in PR #12; actual follow-up CI and workstation benchmarking still to verify.

Early stopping is deliberately deferred. See [handover](early_stopping_handover.md) for a separate-agent task.

### Monitoring export refinement

The monitor now distinguishes schema-v3 fixed-weight and schema-v4 online training accuracy in exports. It prefers measured epoch/batch timing where available, with log intervals as a fallback for older runs. Exports include per-repetition best/latest diagnostic summaries and within-LR paired L2 contrasts versus zero, restricted to shared seeds with exact full-budget histories; cross-GPU comparisons are flagged. The current grid can be monitored using an isolated copy of the monitor script without altering the active checkout. Early-stopping replay/policy development is explicitly deferred to the separate handover. New regression tests cover timing-source precedence and paired comparison eligibility. New CI verification pending; no workstation benchmark launched.


## D10 interim results and D11 cadence decision — 2026-12-10, 13:16

Source: user-provided `rsnn_analysis_20261210_131654.zip` (read-only export of `controlled_rsnn_20261210_112212_827979_545064`). Recomputed from epochs.csv, cross-checked against summary.json. Coverage: 422/810 epochs (52.1%), including 360 exact NPZ epochs (12 full-budget repetitions, seeds 42 and 43 for each of the first six conditions), 62 rounded log-only epochs from seed 44. No export read errors. Highest LR 0.07944159 still queued. Analysis below excludes incomplete repetitions and test metrics. No inference of statistical significance from two seeds.

| LR | L2 coefficient | Seed 42 best val % | Seed 43 best val % | Mean best val % | Mean epoch-30 val % |
|---:|---:|---:|---:|---:|---:|
| 0.00191660247 | 0 | 44.44 | 42.22 | 43.33 | 40.45 |
| 0.00191660247 | 0.001 | 41.53 | 40.69 | 41.11 | 38.42 |
| 0.00191660247 | 0.01 | 38.13 | 37.22 | 37.67 | 31.11 |
| 0.01 | 0 | 81.53 | 80.69 | 81.11 | 77.85 |
| 0.01 | 0.001 | 83.33 | 81.53 | 82.43 | 80.00 |
| 0.01 | 0.01 | 77.78 | 74.03 | 75.90 | 75.90 |

LR 0.01 is more promising than 0.00191660247 in these two seeds. At LR 0.01 moderate L2 improves mean best validation by 1.32 percentage points and lowers final hidden spikes/sample/neuron by 13.5% relative to L2=0; strong L2 lowers activity by 49.2% with a 5.21 pp reduction in mean best validation. These are descriptive associations, not causal findings: the L2=0 reference ran on Quadro RTX 6000, both regularized conditions on A6000. The regularized vs unregularized arms at the lower LR also include a GPU mismatch. The same split seed is shared, so seeds do not constitute independent data partitions.

### Final-epoch diagnostics, LR 0.01 (mean of seeds 42 and 43)

| Metric | L2=0 | L2=0.001 | L2=0.01 |
|---|---:|---:|---:|
| Validation expected accuracy (%) | 77.85 | 80.00 | 75.90 |
| Validation hidden spikes/sample/neuron | 46.461 | 40.195 | 23.617 |
| Validation classification NLL | 0.9374 | 0.7011 | 0.8289 |
| Validation mean true-minus-strongest-competitor margin | 10.108 | 9.342 | 5.304 |
| Validation tie fraction (%) | 5.83 | 4.17 | 8.75 |
| Validation output silence (%) | 0 | 0 | 0 |
| Mean correct output spike count | 48.796 | 37.625 | 16.700 |
| Mean strongest incorrect output spike count | 38.688 | 28.283 | 11.396 |
| Mean incorrect output spike count (per incorrect class) | 22.698 | 15.593 | 5.588 |
| Training classification loss (batch-mean aggregation) | 0.868406 | 0.849033 | 0.831932 |
| Training weighted L1 loss | 0.068746 | 0.059846 | 0.035385 |
| Training weighted L2 loss | 0 | 2.621983 | 9.663213 |
| Training total loss | 0.937152 | 3.530861 | 10.530530 |

Loss decomposition checked on all 360 exact epochs: max absolute residual between total loss and sum of components = 1.42e-14. L2 contributes 74.3% / 91.8% of the final total at coefficients 0.001 / 0.01. This does not establish gradient dominance. Hidden-activity regularization suppresses both correct and incorrect output activity, not specifically competitors; absolute margins decrease with increasing L2 at the final epoch. Moderate L2 nevertheless yields lower validation NLL and higher expected accuracy in this partial sample. Activity is not a direct energy measurement.

Validation has 20 examples per class (120 total). Class J's final expected accuracy at LR 0.01 is 60.83%, 58.75%, 35.83% across L2=0, 0.001, 0.01; K is 100% in all three. Inspect per-class margins/confusions after completion. Of 12 completed repetitions, 10 attain their last best validation accuracy after epoch 15 and 9 after epoch 20. This evidence is relevant to the separate early-stopping workstream; no new stop rule is proposed here.

### D11 approved evaluation-cadence decision

Across 360 exact epochs, fixed-weight expected training accuracy minus online expected training accuracy has mean +0.8718 pp, mean absolute difference 2.6482 pp, 90th percentile absolute difference 5.7194 pp and maximum absolute difference 14.6429 pp. At epoch 30 for LR 0.01, online/fixed-weight expected training accuracy (%) is 75.48/76.38 (L2=0), 77.30/77.68 (0.001), and 69.36/71.28 (0.01). Online accuracy is useful for tracking optimization but not an exact same-checkpoint generalization-gap measurement. Differences can be substantial at individual epochs.

Decision approved after review: future learning-rate HPO defaults to train_eval_interval=0 at the launcher, worker CLI and programmatic backbone; encoding HPO likewise sets 0 in FIXED_TRAINING_PARAMS. Ordinary training and controlled research grids retain interval 5. Explicit overrides remain available for learning-rate HPO and research. Validation cadence, optimization objective, checkpoint selection, selected-model train evaluation and test evaluation are unchanged. Keep missing fixed-weight metrics as NaN/null. Do not mix v3 fixed-weight acc_train curves with v4 online acc_train curves. Legacy early stopping remains unchanged and requires interval 1; redesign is deferred.

This saves up to one full training-set inference pass per epoch during HPO, not the selected-model evaluation after training. Actual throughput savings and trajectory equivalence on GPU require matched benchmarking; neither is established by the accuracy-gap analysis. Observed rolling throughput at this snapshot: 2.1 epochs/min on GPU 0 and 1.5 on GPU 1. Do not modify the active schema-v3 checkout or queued jobs.

### Follow-up hypotheses (not yet implemented or approved for GPU launch)

- Complete the full three-seed, three-LR grid before choosing settings; recheck paired contrasts and GPU confounding.
- Consider a smaller L2 range (e.g. 0.0001, 0.0003) and separate classification/regularization gradient norms on a small diagnostic run; do not infer gradient influence from loss magnitude alone.
- Investigate class J, per-class margins and correct vs competing score distributions. Consider regularization schedules only after reviewing full results.
- Benchmark interval 0 vs 1 vs 5 and GPU concurrency at matched conditions; use actual epoch and full-grid wall time.
- New cadence defaults and regression tests committed; fresh CI verification pending.


## D16–D20 instrumentation/export workstream — 2026-12-10

At 14:05:23 the active six-class experiment reported 599/810 epochs (73.95%), first six conditions SUCCEEDED, 18 full repetitions, high-LR conditions 007/008/009 at 28/26/5 of 90. Latest accuracies are not condition objectives. All workers remain on their original checkout; no new experiments launched. Review the separate early-stopping research plan on feature/rsnn-early-stopping for offline policy findings; do not implement stopping or replay here.

| ID | Priority | Status | Decision / deliverable |
|---|---|---|---|
| D16 | P0 | Implemented, CPU CI passed through f02fe538 | Existing seven timing fields retained; exact boundaries documented, measured repetition sidecars and worker timestamps; first epoch measured in v4 |
| D17 | P0 | Implemented, CPU CI passed through f02fe538; final export refinements pending CI | Versioned read-only research ZIP using monitor, explicit metric allowlist, source-specific timing, exact conflict and duplicate reporting, stable scoped IDs; generic ordinary/HPO result folder discovery |
| D18 | P0 | Implemented, CPU CI passed through f02fe538 | Capture executing Git revision and dirty status, GPU model, split membership fingerprint, per-repetition metadata; historical gaps left unknown |
| D19 | P1 | Implemented, CPU CI passed through f02fe538 | Add per-class NLL, p10/p25 margins, per-class median/positive margin; opt-in effective-weight telemetry via production fixed-grid STE, no extra forward; cost benchmark pending |
| D20 | P1/P2 | Proposed/deferred | Per-sample validation diagnostics and sampled BPTT gradient-component measurements; approval needed for additional cost-sensitive instrumentation |

The [research export schema and handover contract](research_export_schema.md) defines the new flag, archive members, identity/deduplication scope, per-field source, exact-full-budget eligibility, timing boundary/overhead distinction, metadata, optional weight telemetry definitions and storage estimates. Schema v4 extensions are additive (existing metric definitions unchanged); exchange schema independently versioned v1. The existing watch/CSV/plots remain available. No early-stop policy or retrospective replay is implemented on this branch. Coordinate v1 adapter with the early-stopping agent before assuming compatibility.

P0 limitations: current schema-v3 run cannot provide measured epoch-1 or new repetition phase timing, split hash or Git/GPU metadata retroactively if not saved. File-stat dataset identity is not a content hash. Generic HPO discovery does not query the manager/SQLite, so unknown condition status remains unknown; ambiguous historical acc_test is excluded rather than mapped to validation. Export is best-effort live, not globally atomic; cross-snapshot reconciliation and direct-trial versus grouped scope are consumer concerns. No actual workstation GPU performance benchmark, per-sample telemetry, or extra gradient passes yet.

CI: previous approved cadence commit 7c8ac5088b5cba3ad41d15c4d586fc3423b33ef5 Health Check passed (run 48545953835). Research export regression commit 959b85de8332ad0cc4108f69301f7554bee03784 passed (run 48553524878). Weight telemetry unit tests commit 62ca25b37349d0e1c61cf4d9dbe635d5af507b91 passed (run 48553928362). Integration timing/provenance and seeded telemetry equivalence commit f02fe538adcd2c839596fd84499d1c1a9b6f702f passed (run 48554074455). Latest timing-source refinement 36827fe320768acf101e8fc2c703b587b3bc3e13 CI in progress at review. Final head CI must be checked before approval/merge. No workstation environment modified; tests were executed in GitHub CI, not a local workstation worktree.


## N1 implementation naming note — 2026-12-17

The current local metric names are `true_class_score`, `max_other_class_score`, `total_other_class_score`, `expected_correctness_per_sample`, `mean_hidden_spike_count`, `zero_score_row`, `score_log_probabilities`, `score_probabilities`, `sample_metric_matrix` and `target_class_ids`. Evaluation uses `classification_activity`; the historical trace tuple's first list is `readout_activity_batches` (BPTT spikes or e-prop probabilities). See the [current code naming reference](rsnn_code_naming_reference.md). All persisted metric keys, column ordering, definitions, aggregation rules and historical evidence in this document remain unchanged. N1 is statically and numerically verified within the tested scope and accepted on 2026-12-17 ([closure](rsnn_n1_closure.md)). No new diagnostic or HPO policy is introduced.
