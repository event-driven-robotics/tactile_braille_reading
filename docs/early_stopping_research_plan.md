# RSNN early-stopping research: living plan and progression tracker

**Updated:** 2026-12-10  
**Branch:** `feature/rsnn-early-stopping`  
**Starting revision:** `7d5af29b814c49e1ca14168156220e1c0796e394` (schema v3; [passing Health Check](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/48523888672))  
**Status:** ES0–ES1 approved and initialized; ES2–ES4 initial offline implementation committed; 10 targeted tests passed locally; data validation pending. No active stopping policy approved.

## Purpose and scope

Design and empirically validate a scientifically defensible, causal, multiclass-first early-stopping policy for tactile Braille RSNNs. Protect delayed learning and preserve validation-selected models and HPO quality while reducing unnecessary training. Support arbitrary C >= 2, BPTT, Frenkel and Bellec e-prop, and quantized/unquantized training. Binary is a corner case.

The diagnostics workstream is PR #12 (`feature/rsnn-metric-diagnostics`). Its current handover and plan are [early_stopping_handover.md](https://github.com/event-driven-robotics/tactile_braille_reading/blob/b7d2df6b038b093f3e6f622b4046db7b69a7c0e4/docs/early_stopping_handover.md) and [rsnn_metric_diagnostics_plan.md](https://github.com/event-driven-robotics/tactile_braille_reading/blob/b7d2df6b038b093f3e6f622b4046db7b69a7c0e4/docs/rsnn_metric_diagnostics_plan.md). Those links intentionally pin the reviewed handover; that newer head has failed CI and is not the base of this branch.

### Non-negotiable constraints

- Do not modify the active six-class experiment, its workstation checkout, queued workers, shared input data or Python/NNI environment; do not launch GPU jobs without approval.
- Never use test data, test accuracy or test loss for policy inputs, calibration, evaluation of policies, model selection or HPO.
- Do not redesign loss, quantization, scheduler or metric infrastructure; keep checkpoint selection and optimization separate.
- Initially add only offline research code and tests. Do not connect policy code to runtime training until the evidence is reviewed and user explicitly approves activation.
- New stopping remains opt-in and disabled by default; each HPO trial still evaluates all prescribed seeds. No trial pruning or silent changes to objective.
- Scientific correctness takes precedence over backward compatibility. Keep historical metrics and schema versions distinguishable.
- No merge into main or diagnostics branch without approval. Use separate worktree; prefer the latest verified passing diagnostics revision when integrating later.

## Progression tracker

Update this table on every substantive research commit. Mark a milestone Done only with linked evidence and tests where applicable.

| ID | Status | Deliverable / acceptance |
|---|---|---|
| ES0 | Done | Reviewed handover, diagnostics schema and repository state; selected verified CI baseline. |
| ES1 | Done | Isolated branch from passing revision; this living tracker and decisions recorded. |
| ES2 | Initial implementation; verification pending | Read-only adapters for historical exports and schema-v3/v4 histories; strict completeness, provenance, metric semantics, no test-data inputs; causal replay engine. |
| ES3 | Initial implementation; verification pending | Research-only policies P0–P5, explicit state and decisions, bounded parameter grid, no imports from live training. |
| ES4 | Initial 10 tests passed locally; broader coverage pending | Synthetic regression tests including delayed learning, multiclass imbalance, missing values, nonfinite metrics, independent state and prefix invariance. Run CPU tests and record results. |
| ES5 | Reconstructed historical replay complete; stress-test evidence | Historical tvm4lyk7 replay; request final export; distinguish noise and old objective; stress test, not primary calibration. |
| ES6 | Pilot partial: 2/9 conditions, 6/27 repetitions | Six-class pilot replay, characterize learning and late recovery, quantify savings/regret/false stops, class and seed effects, threshold sensitivity. |
| ES7 | Not started | Freeze one candidate and thresholds after pilot screening; document alternatives and tradeoffs. |
| ES8 | Waiting for future data/approval | Independent full-budget validation on new seeds/conditions; BPTT, Frenkel/Bellec e-prop, quantized/unquantized; consider longer horizons. |
| ES9 | BLOCKED: explicit approval | Implement approved opt-in policy in shared loop; validation only, independent checkpoint selection, repetition-level stops, metadata, unchanged disabled path. |
| ES10 | Not started | Integration tests, CI, docs and separate PR; no merge without approval. |

## Evidence registry

| Dataset | Status / use |
|---|---|
| Historical NNI `tvm4lyk7` | Stopped. 09:35 snapshot: 76 complete trials, 228 repetitions, 6840 epochs, G/H, 3 hidden, BPTT/8-bit, seeds 42–44, split seed 42. Sampled accuracy, old unnormalized L2, legacy training aggregation. Final export requested; not yet available in this conversation. |
| `controlled_rsnn_20261210_112212_827979_545064` | User-run active grid on original revision 7d5af29; six classes G–L, 12 hidden, BPTT/8-bit, LR 0.00191660247/0.01/0.07944159 x normalized L2 0/0.001/0.01, fixed L1 0.0015, seeds 42–44, split seed 42, expected validation accuracy, 30 epochs, 810 planned epochs. Await full histories. |
| Independent follow-up | Not yet designed or authorized. Needed to test generalization and horizon dependence. |

Historical observations from previous snapshot analysis and the handover: 136/228 repetitions ended near ln(2) total loss; all seed-44 accuracy curves were identical; DMPKz/seed 42 first exceeded chance at epoch 25, peaked at 60% at epoch 28; total loss fell substantially before accuracy improved. This does not establish exact ties, silence or classification-loss improvement because component histories and scores were absent. Historical sample count 40 is inferred, not independently verified. Earlier exploratory policies did not meet all targets; results are not a held-out evaluation. Do not transfer thresholds to normalized L2 or expected-accuracy training.

## Metric contract and interpretation

- Primary selection metric: configured validation accuracy (expected for the current pilot); preserve existing micro accuracy and latest tied best checkpoint semantics. Do not silently substitute macro accuracy or NLL.
- Expected correctness is 1/k if target belongs to k maximum-score winners, else zero. Uniform scores yield 1/C; uniform classification NLL = ln(C). Above-chance micro accuracy alone is not evidence of discrimination, especially with imbalance.
- Validation NLL / ln(C) is a useful reference scale, not a universal cross-method calibration. BPTT scores are summed output spikes; e-prop scores are summed membrane softmax values and NLL is monitoring only.
- Validation margins (true score minus strongest rival), mean/median and sign fractions; per-class expected accuracy/margins and class counts; exact tie fraction, normalized score entropy, hidden spikes. Physical output silence applies to BPTT only. Missing/inapplicable values are not zero.
- Training classification NLL, raw/weighted regularizers and total loss are separate. Regularization progress alone is not evidence of discrimination, but may precede learning.
- Schema v3 acc_train is fixed-weight end-of-epoch; v4 acc_train is online sample-weighted expected accuracy. v4 fixed-weight train_epoch_* may be sparse; honor train_epoch_evaluated and never forward-fill. Validation occurs every epoch.
- Legacy accuracy and historical total loss cannot be reinterpreted as expected accuracy or separated NLL. Each replay policy declares required fields and eligible cohorts.

## Research candidates (not production defaults)

| Policy | Rule to evaluate |
|---|---|
| P0 | No stopping / full budget; fixed-epoch truncations as additional baselines. |
| P1 | Actual legacy chance-plus-training-accuracy check; label historical vs newer training metric semantics; do not enable in expected mode. |
| P2 | Validation accuracy patience with minimum duration; compare patience accumulating during vs after warm-up. |
| P3 | P2 plus safeguard for meaningful validation classification NLL improvement; compare adjacent causal median windows or best-so-far patience. Principal candidate. |
| P4 | P3 plus margin-progress safeguard; ablation to measure incremental value, with score-type-aware scale. |
| P5 | Conservative persistent uniform-output/inactivity branch; use ties, entropy, NLL, margins and hidden activity, physical silence only when applicable. Distinguish from learned plateau and protect delayed learning. |

Illustrative search space: minimum epochs 10/15/20/25; patience 5/8/10/15; adjacent windows 3/5; normalized NLL decrease 0.005/0.01/0.02 absolute units of NLL/ln(C) (relative change may be a separate explicitly named variant); near-uniform guard 20/25/30. Accuracy delta to be calibrated from validation size, expected-correctness granularity and noise, not binary-specific thresholds. Start with a small prespecified subset; avoid fitting a large grid to 27 trajectories. Distinguish last meaningful progress from best checkpoint; ties do not automatically reset patience. If required observations are missing, do not stop on insufficient evidence; invalid nonfinite required metrics are failures, not successful stops. Maximum budget is separate.

No causal rule can distinguish identical observed prefixes whose futures differ. Include late recovery after epoch 24 as a regression and quantify residual risk; 30-epoch runs cannot establish behavior beyond that horizon.

## Offline evaluation protocol

1. Load read-only copies of complete histories; record experiment ID, commit/schema, class count/order, class counts, seed, split, learning method, quantization, parameters, hardware and timing provenance. Validate epochs, finite required fields, selection metric, seed completeness and full-budget objective. Exclude incomplete trajectories from definitive replay-quality scoring and report exclusions. Never ingest test fields as features or outcomes.
2. Explore onset, first/final best epochs, tie/entropy/activity patterns, NLL/margin trends and late recovery, by condition/seed. Compute noncausal first-best oracle as a descriptive upper bound on zero-accuracy-regret savings, never a deployable policy.
3. Replay each policy on prefixes only. No full-history normalization, future-dependent thresholds, or calibration using held-out curves. Reuse the same policy implementation if eventually integrated live. Require reproducible configs and stable stop reason.
4. Calculate saved epochs and estimated saved epoch wall time where supported; separate measured timings from log-derived estimates and distinguish sum of worker time from parallel experiment makespan.
5. For each run, regret = max(full validation accuracy) - max(prefix validation accuracy). Report mean, tail, max, fraction of stops with any regret and with >1/2/5 pp regret, denominator both stopped and all runs; report no-stop denominators as N/A. Compare selected checkpoint per-class accuracy/margins, macro accuracy and later sustained learning (define and freeze onset criterion before held-out assessment).
6. Aggregate trial objectives as mean of all seed maxima. Report average-rank Spearman, tie-aware top-k recovery, selected-condition regret, Pareto frontier, paired seed/condition analysis. Undefined rankings must be flagged. Retrospective replay does not reproduce TPE proposals or asynchronous scheduling.
7. Historical data is stress-test only. Pilot (27 runs, 9 conditions, 3 paired seeds) screens candidates; leave-one-seed/condition-out is a sensitivity check, not independent validation. Freeze rule and thresholds before independent full-budget runs. Report uncertainty at repetition/condition level, not epochs as independent samples; limited seed count constrains inference.
8. Preliminary targets, not pass-at-all-costs: >=25% epoch reduction, <=1 pp mean regret, Spearman >=0.95 when defined, >=9/10 tie-aware top-10 recovery when enough conditions exist; minimize severe false stops, per-class harm and missed late learning. Report attainable tradeoff even if savings are smaller. No active policy until review.

## Planned implementation (offline only through ES4)

- `utils/early_stopping.py`: dependency-light pure observation/config/state/decision types and research policies; no training-loop import yet.
- `scripts/analyze_early_stopping.py`: adapter/replay CLI, reuse existing HPO loader where appropriate; JSON/CSV results and optional plots, no writes into input directories.
- `scripts/tests/test_early_stopping.py`: synthetic prefix-causality, warm-up, meaningful/tied progress, delayed learning, collapse/recovery, overfitting, C>=3, e-prop applicability, missing and invalid observations, disabled behavior and state reset.
- `scripts/tests/test_analyze_early_stopping.py`: schema adapters, complete trial validation, test-field exclusion, objective/ranking/regret correctness, timing and missing metadata.
- This document: maintain milestones, decisions, exact commands, hashes, data versions, blockers and next actionable task.

## Worktree isolation on workstation

From a shell independent of the experiment, assuming origin points to the shared GitHub repository:

```bash
cd ~/code/tactile_braille_reading
git fetch origin
git worktree add -b feature/rsnn-early-stopping \
    ../tactile_braille_reading_early_stopping \
    origin/feature/rsnn-early-stopping
cd ../tactile_braille_reading_early_stopping
git branch --show-current
git status --short --branch
git worktree list
```

If the local branch already exists use `git worktree add ../tactile_braille_reading_early_stopping feature/rsnn-early-stopping` instead. Do not switch, pull, reset, clean or edit the original checkout while jobs are active. Fetch updates refs only. Pull future development commits from the new worktree using `git pull --ff-only`; keep local edits committed or coordinated before pulling. Use a separate VS Code window/terminal. Untracked data/artifacts are not copied automatically; use read-only exports in a separate analysis location. Shared Python environment and GPU are still shared resources: no package changes, no concurrent GPU training without approval, and keep logs/results isolated.

## Decision and evidence log

- 2026-12-10: User agreed to ES1–ES4 offline development, isolated branch and living tracker. Explicit separate approval still required to enable stopping.
- 2026-12-10: Verified PR #12 is open, head b7d2df6 failed Health Check ([run](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/48528389162)); latest successful branch revision 7d5af29 selected. Later schema-v4 code can be integrated only after review/CI. No experiment access or changes.
- 2026-12-10: Created `feature/rsnn-early-stopping` from 7d5af29. This commit is documentation only; no runtime behavior changed and no new tests executed.

## Next actionable task

Implement ES2: define validated, versioned observation/trajectory records and a causal replay interface, then test against synthetic complete/incomplete histories before implementing the candidate policy family. Obtain final historical export and completed six-class per-epoch validation diagnostics via read-only export when available. Do not wait for GPU experiments to develop the offline framework.

## Initial offline implementation (2026-12-10)

Added the pure prefix decision engine, historical ZIP and controlled NPZ adapters, prespecified small policy grid, JSON replay reports, and synthetic regression tests. No training imports or changes. P5 tests persistent uniform output with a conservative guard; it is not a proof of irreversible inactivity. Missing diagnostics protect against stopping; the legacy comparator is only eligible for legacy accuracy. No active runtime policy approved. Initial implementation deliberately does not yet include CSV monitor adapters, full per-class/seed uncertainty summaries, held-out calibration, or plots. These remain follow-up work. Run `python -m pytest scripts/tests/test_early_stopping.py scripts/tests/test_analyze_early_stopping.py -q` and `python scripts/analyze_early_stopping.py --historical /path/to/snapshot.zip --output /tmp/es_replay` from the isolated worktree. Tests/CI not yet verified at commit time.

## Local verification (2026-12-10)

User reported `python -m pytest scripts/tests/test_early_stopping.py scripts/tests/test_analyze_early_stopping.py -v` on the isolated workstation worktree: **10 passed, 1 warning in 0.22 s** (Python 3.12.3, pytest 9.2.0). Warning is a typeguard `ast.Str` deprecation, not a stopping-policy failure. This verifies initial synthetic tests, not empirical reliability, all planned tests, or full CI. User deleted the previous export ZIPs; recreate a validation/training-only snapshot using `read_nni_database` and `read_local` from `scripts/analyze_training_hpo.py`, pointing to the original results directory and read-only NNI SQLite DB. Controlled replay can read successful conditions directly from the original results directory without modifying it; write reports elsewhere. No active stopping approved.

## First real-data replay (2026-12-10, export 13:31)

User ran the offline analyzer from the isolated worktree (initial policy implementation b72b38e, tracker 3fc772e) and supplied `early_stopping_research_bundle.zip`, `tvm4lyk7_snapshot.zip` and `multiclass_data.zip`. All 80 completed historical conditions were included (240 repetitions, 7200 epochs; 0 read/replay issues). The stopped NNI database still reports eight RUNNING jobs; exclude these. Final total loss within 1e-6 of ln(2): 140/240; all 80 seed-44 validation trajectories remain identical. Historical oracle epoch saving 35.3472%. Legacy rule saved 63.61% with 7.53 pp mean regret, Spearman 0.0232. Fixed 24 saved 20% with 0.57 pp mean regret and rho 0.798. None of the initial historical policies met all original research targets; sampled accuracy and old L2 confound calibration.

Multiclass snapshot includes fixed_002 (LR 0.00191660247, L2 0.001) and fixed_004 (LR 0.01, L2 0), both GPU 1, each seeds 42–44 and 30 epochs. Seven incomplete conditions correctly excluded. Schema v3; 120 validation samples (20/class); training loss decomposition verified across all 180 epochs to within 3.6e-15 absolute. No timing coverage. Mean best expected accuracy 43.7963% and 75.1852% respectively; LR and L2 differ simultaneously, so no causal attribution. First-best epochs (seed order): 15/16/28 and 28/29/17. Three of six first reach best after epoch 25. Oracle epoch saving 47/180 (26.11%).

| Policy (warm-up/patience) | Epochs saved | Mean regret (pp) | Stopped runs |
|---|---:|---:|---:|
| Fixed 20 | 60/180 | 4.1435 | 6 |
| Fixed 25 | 30/180 | 1.7361 | 6 |
| Patience 20/8 | 18/180 | 0 | 3 |
| Dual 20/8 | 6/180 | 0 | 2 |
| Margin 20/8 | 4/180 | 0 | 1 |
| Patience 25/5 | 18/180 | 0.3935 | 4 |
| Dual 25/5 | 9/180 | 0.3935 | 3 |
| Margin 25/5 | 4/180 | 0 | 1 |
| Uniform | 0/180 | 0 | 0 |

Concrete late recovery: fixed_004 seed42 patience and dual 25/5 stop at epoch27 (79.1667%), best at epoch28 (81.5278%), regret 2.3611 pp. At epoch27 normalized NLL median-window improvement is -0.05046 (worsening), but mean margin median-window gain is +0.10833 native score units; margin safeguard continues. Conversely fixed_002 seed42 has best accuracy at epoch15 but NLL falls 5.3411 to 2.5625 from epoch20 to30; dual prevents a stop without additional accuracy maximum. This may still be scientifically meaningful discrimination progress. fixed_002 seed44 exceeds uniform accuracy first at epoch14 and best occurs epoch28; fixed cutoff20 misses 12.5 pp, including 40 pp for class L at selected checkpoints. All six have zero silent-output fraction by epoch30. No evidence yet about persistent uniform failure in remaining seven conditions.

No policy frozen, no runtime changes. These are exploratory results on only two nonrandomly completed conditions, not independent validation. Top-k/rank correlations are uninformative for two conditions. Per-class outcomes, confidence/late-learning definitions, sensitivity and timing remain follow-up tasks. Next: use remaining full-budget histories to evaluate unchanged candidate grid and distinguish retained accuracy from later loss/margin improvement. Do not select thresholds on this partial snapshot. Request final controlled export (same exporter, fresh output directory). No test outcomes used.
