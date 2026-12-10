# Early-stopping research handover (separate agent)

## Task

Design, validate, and only then implement a multiclass-aware early stopping policy for the tactile Braille RSNN repository. Do not modify the active experiment, and do not conflate early stopping with loss optimization, checkpoint selection, or NNI trial pruning.

## Repository and baseline

- Repository: event-driven-robotics/tactile_braille_reading.
- Current diagnostics work: PR #12, branch feature/rsnn-metric-diagnostics. Start from the latest reviewed/CI-passing revision containing this work (prefer main after merge; otherwise create a separate branch from the verified feature revision). Check actual branch/CI state before editing.
- Read docs/rsnn_metric_diagnostics_plan.md and README.md. Inspect utils/train_snn.py, utils/classification_metrics.py, utils/validate_snn.py, utils/nni_braille_reading_rsnn.py, scripts/braille_reading_rsnn.py, utils/nni_training_param_optimization_backbone.py, scripts/run_controlled_rsnn_experiment.py, scripts/monitor_controlled_rsnn.py and relevant tests.
- Primary use case is multiclass Braille (arbitrary C >= 2); binary G/H is a corner case.

## Evidence and data

- Historical stopped NNI experiment tvm4lyk7: binary G/H, 30 epochs, 3 hidden neurons, 8-bit BPTT, seeds 42–44. The 09:35 snapshot had 76 completed trials, 228 repetitions, 6840 epochs. All seed-44 validation trajectories were identical; 136/228 repetitions ended near ln(2) total loss. One run first exceeded 50% validation accuracy at epoch 25. Random discrete ties and old unnormalized L2 confound the historical results. Do not infer silence, loss components or exact ties from total loss alone. Request the final export if needed.
- Current controlled experiment: controlled_rsnn_20261210_112212_827979_545064, six classes G H I J K L, 12 hidden, 8-bit BPTT, 3 LRs x 3 normalized L2 coefficients x seeds 42–44, fixed split seed 42, 30 epochs, 810 planned epochs, expected validation accuracy, early stopping disabled. The user runs it on the workstation; do not touch the running process or checkout, including queued jobs. Ask user for read-only analysis export/NPZ histories when available.
- Schema v3 has complete per-repetition diagnostics once saved; schema v4 adds incremental epoch JSONL and explicit timing. acc_train semantics differ: v3 fixed-weight train accuracy, v4 online expected accuracy. v4 fixed-weight train_epoch_* may be missing between evaluations; use train_epoch_evaluated and do not impute. Validation is evaluated each epoch.
- Expected accuracy = 1/k if target belongs to k maximum-score winners, otherwise 0. For uniform ties, expected chance is 1/C; for uniform scores classification NLL = ln(C). Margin is true-class score minus strongest competing score. BPTT score is summed output spikes; e-prop score is summed membrane-softmax. E-prop NLL is monitoring only, output silence not applicable. Training total loss includes weighted L1/L2 for BPTT, not validation NLL.

## Work requested

1. Review full-budget trajectories, delayed learning, expected accuracy (micro/macro/per-class), classification NLL, margins, tie fractions, activity, and separated regularizers. Establish data availability and limitations. Never use test metrics for rule design or selection.
2. Propose a small set of explicit, interpretable candidate policies: distinguish persistent inactivity/near-uniform scores from ordinary slow learning and plateau after successful learning. Consider minimum warm-up, patience, trends, noise and class imbalance, and how to handle BPTT vs e-prop and quantization. Do not assume one threshold fits all class counts or score scales.
3. Offline replay candidates against full-budget runs using only observations up to each hypothetical stop epoch. Measure epochs and wall time saved, later missed validation gains, loss of best achievable validation accuracy, false-stop rate and per-class failure. Report uncertainty, seed/condition dependence, and sensitivity to thresholds. Separate calibration from held-out evaluation (e.g. by seed/condition or a new controlled experiment); guard against overfitting. Compare with no stopping and the existing legacy chance-plus-threshold rule. A 15-epoch warm-up is not automatically safe: historical learning began after epoch 24.
4. Present design, tradeoffs, evidence, and recommendation for user approval BEFORE changing runtime behavior. Then implement only approved policy, opt-in initially. Use validation or explicit online diagnostics, never test data. Keep checkpoint selection and optimization objectives unchanged. Distinguish within-repetition stop from pruning a whole HPO trial. Ensure full-budget HPO comparability and no silent objective changes; explicitly document incomplete-budget semantics if approved.
5. Tests: C >= 3, noncontiguous ties, class imbalance, all-tied/silent networks, noisy/slow improving trajectories, late recovery, e-prop, missing sparse train evaluations, non-finite values, persistence, no test leakage, no stop in disabled mode. Verify CI, update tracker and documentation; use separate PR. Do not merge or launch GPU training without approval.

Deliver first: design review, available evidence, candidate replay protocol, and explicit decision points. Do not implement an unvalidated early-stopping heuristic just to save time. User prioritizes scientific correctness over backward compatibility and wants clean naming.
