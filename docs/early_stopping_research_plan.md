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
| ES2 | v1 reader locally verified; first real export independently audited | Read-only adapters for historical exports and schema-v3/v4 histories; strict completeness, provenance, metric semantics, no test-data inputs; causal replay engine. |
| ES3 | Initial implementation; verification pending | Research-only policies P0–P5, explicit state and decisions, bounded parameter grid, no imports from live training. |
| ES4 | 18 targeted tests passed locally; broader coverage pending | Synthetic regression tests including delayed learning, multiclass imbalance, missing values, nonfinite metrics, independent state and prefix invariance. Run CPU tests and record results. |
| ES5 | Reconstructed historical replay complete; stress-test evidence | Historical tvm4lyk7 replay; request final export; distinguish noise and old objective; stress test, not primary calibration. |
| ES6 | Pilot partial: 23/27 exact repetitions independently replayed (690 epochs) | Six-class pilot replay, characterize learning and late recovery, quantify savings/regret/false stops, class and seed effects, threshold sensitivity. |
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

## Expanded paired pilot evidence (2026-12-10, monitor export 13:16)

Source: user-provided `rsnn_analysis_20261210_131654(1).zip`; independently read epochs.csv, conditions.csv, repetitions.csv, paired_l2_comparisons.csv and summary.json. Cross-checked the updated [diagnostics plan](https://github.com/event-driven-robotics/tactile_braille_reading/blob/feature/rsnn-metric-diagnostics/docs/rsnn_metric_diagnostics_plan.md). This earlier-time export contains 422 rows, of which 360 exact NPZ epochs are 12 full-budget repetitions (first six conditions, paired seeds 42/43); the other 62 are rounded log-only epochs from incomplete seed-44 repetitions. No read issues; validation has 20 examples per class, 120 total; exact expected accuracy agrees with acc_validation; loss decomposition max residual 1.42e-14. Highest LR still absent. The previously examined six-repetition export overlaps; do not concatenate or treat these as independent. The monitor subset is not a complete three-seed condition-level HPO evaluation. All findings exploratory.

### Recomputed prefix replay (unchanged b72b38e policy semantics)

Accuracy delta 0, adjacent windows 3, normalized NLL absolute improvement threshold 0.01, native mean-margin threshold 0, patience accumulates during warm-up, uniform guard 25. Existing pure policy logic independently reproduced in offline analysis; repository CLI currently does not directly consume monitor ZIPs. Fixed 10/15 added here only as descriptive comparators.

| Policy (warm-up/patience) | Epochs saved / 360 | Mean regret (pp) | Max regret (pp) | Early stopped | Missed gain |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 10 | 240 | 24.2072 | 41.3889 | 12 | 12 |
| Fixed 15 | 180 | 16.2384 | 34.7222 | 12 | 10 |
| Fixed 20 | 120 | 4.6238 | 12.7778 | 12 | 9 |
| Fixed 24 | 72 | 2.4306 | 7.0833 | 12 | 7 |
| Fixed 25 | 60 | 1.8519 | 6.9444 | 12 | 6 |
| Patience 10/10 or 15/10 | 14 | 0 | 0 | 3 | 0 |
| Dual 10/10 or 15/10 | 3 | 0 | 0 | 2 | 0 |
| Margin 10/10 or 15/10 | 0 | 0 | 0 | 0 | 0 |
| Patience 20/8 | 20 | 0 | 0 | 3 | 0 |
| Dual 20/8 | 3 | 0 | 0 | 2 | 0 |
| Margin 20/8 | 0 | 0 | 0 | 0 | 0 |
| Patience 25/5 | 32 | 1.4931 | 6.9444 | 9 | 4 |
| Dual 25/5 | 13 | 1.2847 | 6.9444 | 5 | 3 |
| Margin 25/5 | 7 | 1.0880 | 6.9444 | 2 | 2 |
| Uniform | 0 | 0 | 0 | 0 | 0 |

First-best oracle 69/360 = 19.17%; 25% zero-regret savings impossible on this subset. The target is a research aspiration, not a requirement to stop learning. No policy frozen. Zero observed regret among three early stops is weak evidence, and zero stops provide no safety evidence.

### Hyperparameter-specific late recovery and fairness

At LR 0.01 all six runs improve after epoch 15. Strong normalized L2=0.01 (fixed_006, GPU 0) reaches best at epoch 30 for both seeds; L2=0.001 (fixed_005, same GPU) reaches best at epochs 30/24. Mean missed gains at fixed epoch 25 for LR 0.01: 2.78/1.25/6.53 pp for L2=0/0.001/0.01. No monotone relation established; comparisons vs unregularized are GPU-confounded. Under patience 25/5 mean regret at LR 0.01 is 1.18/1.25/6.53 pp respectively; all 20 epochs saved by zero-regret patience 20/8 come from low-LR conditions fixed_001/002. Report per-LR, L2, seed, device and their paired contrasts rather than only pooled regret. Do not privilege specific hyperparameters using this pilot.

Critical regression cases: fixed_006 seed42 margin 25/5 stops at 25, prefix best 70.8333% (epoch20), full best 77.7778% (epoch30), regret 6.9444 pp. Adjacent three-epoch median normalized NLL improvement ~0.00498 (below 0.01), margin change -0.01667, online training NLL median change -0.12485 (improving). Seed43 stops at 28, prefix best 67.9167% (epoch21), full best 74.0278% (epoch30), regret 6.1111 pp; validation NLL median change +0.05429 and margin -0.90833, online NLL median change +0.06857. Both would be false stops even with existing margin safeguard. Class J at selected checkpoints improves 20%->52.5% and 0%->19.1667%, respectively. Neither has silent outputs during these plateaus. This is a counterexample to treating local stagnation as irreversible or assuming low activity is failure, not proof L2 causally delays learning.

At LR 0.01, moderate L2 is associated with 1.32 pp higher paired mean best accuracy and 13.5% lower final hidden activity versus zero; strong L2 with 5.21 pp lower best accuracy and 49.2% lower activity. GPU assignment confounds those comparisons. Weighted L2 accounts for 74.3%/91.8% of final mean total loss at moderate/strong L2; loss magnitude does not establish gradient dominance. Raw margins may contract as both correct and competitor activity decline, even if accuracy improves. Never use absolute low activity or total training loss alone as a stop signal.

### Extend retrospective evaluation before policy selection

- Preserve original strict full-three-seed NPZ adapter. Add separate monitor ZIP/CSV adapter for exact full-budget repetitions, with explicit paired/common-seed subset semantics, provenance, deduplication by experiment/condition/seed and no mixing rounded or incomplete trajectories. Do not report partial-condition rankings as final HPO rankings.
- Add best validation NLL opportunity missed: min(prefix NLL) - min(full NLL); best mean margin opportunity missed: max(full margin) - max(prefix margin). Keep these separate from accuracy-selected checkpoint differences (NLL/margins at selected checkpoints), and do not imply the NLL and margin optima occur at the same epoch. Include per-class accuracy/margin changes and sustained-progress outcomes. Patience 20/8 has zero accuracy regret but mean NLL opportunity 0.12734 and mean margin opportunity 0.31319 native score units across all 12; all three stopped runs later improve their best NLL and margin.
- Assess threshold sensitivity, multiple-window or consecutive stagnation confirmation, and optional online training classification NLL trend as a finite delayed-learning safeguard, not an unconditional veto for overfitting. Do not tune a rescue threshold to these two failures; freeze candidates before independent evaluation. Explicitly distinguish relative score separation, absolute activity and classification performance. P5 must require evidence of uniform/non-discriminative output plus persistence, not low hidden spikes; physical output silence applies only to BPTT. A stronger guard can reduce savings to zero; report that transparently.
- Future HPO default train_eval_interval=0. New P2–P5 use validation diagnostics, no fixed-weight train requirement. Any training trend uses train_online_* or clearly defined separated optimization loss; no exact generalization-gap claim from online accuracy. Historical P1 comparator remains isolated. Test cadence invariance and missing fixed-weight metrics.
- Timing provenance: 348/360 exact rows have log_interval estimates (first epoch missing in each repetition); none are measured schema-v4 times. Total known worker-epoch interval seconds 33676.685 (epochs 2–30). Patience 20/8 skips 1762.265 estimated seconds (~29.37 min, 5.23% of observed interval time); dual 20/8 skips 258.790 sec; margin 25/5 skips 739.454 sec with regret. Do not report these as measured GPU savings, full budget time or experiment makespan. For schema v4 prefer measured epoch times; report timing source and missingness, measured/estimated separately; account for concurrency, devices and cadence. Same-configuration prospective comparison needed for actual wall-clock benefits.
- Add synthetic/real-trajectory regression coverage for recovery after local NLL and margin stagnation, class-specific late recovery, regularization-driven activity contraction, no fixed-weight training observations, and timing gaps. Continue validation-only stopping and no test metrics, no runtime integration until explicit approval.

Next: implement monitor adapter and richer outcome reporting, then apply fixed policy grid to complete 27-repetition experiment export. No new export request now for this 13:16 snapshot (received); final export still needed. Independent full-budget experiments remain necessary, including e-prop, unquantized networks and possibly longer budgets. This update changes research design and records offline findings only; no policy thresholds, training code, running experiment or workstation checkout changed. 

## Research export v1 integration (2026-12-10)

Reviewed diagnostics schema and D16-D20 at PR #12 head 0ed36ed; functional exporter 36827fe has verified passing Health Check 48554178676. Added independent consumer `scripts/research_export_reader.py`, integrated `--research ZIP [ZIP ...]` into offline analyzer, and added synthetic v1 contract tests. No dependency on training or monitor imports. Keep existing historical ZIP and strict controlled NPZ adapters.

- Validate archive manifest/checksums, canonical identities, observed counts, contiguous full-budget epochs and exact per-field validation provenance. Only same-scope archives may be combined; overlapping IDs deduplicate, exact disagreements and exporter exact_conflict flags quarantine the entire repetition. Unknown metadata stays unknown. Rounded metrics never supply stopping observations; null remains missing. Record input audit including identities, provenance, source flags, read issues and excluded repetitions in research_inputs.json.
- Full exact repetitions in incomplete conditions are eligible for exploratory repetition-level replay. Research v1 does not export a manager-verified objective; suppress condition ranking/top-k rather than present partial trials as final HPO. Report by-condition regret/savings and planned seeds/status. Different source scopes cannot be reconciled automatically.
- Report validation NLL and mean margin opportunities separately from accuracy-selected checkpoint differences, only where full metric coverage exists. Timing separately reports measured epoch, log interval and unavailable observed/skipped epochs and sums; these are not parallel makespan estimates. Preserve optional per-class NLL/margin and weight telemetry fields in audit; not used in existing policies. Added fixed 10/15 descriptive comparators; adaptive policies unchanged.
- Contract feedback for diagnostics agent: structured scoped read issues and sticky flags even for duplicate/corrupt journal omitted in favor of NPZ; ensure log intervals require consecutive epochs; preserve exact NPZ/journal LR/L2 metadata when generic parameters missing; explicit export scope (direct vs grouped) and optional run UUID; optional sanitized recorded validation-only objective + verification provenance to support complete-trial rankings. None requires new training or stopping logic; coordinate additions within v1 if compatible. Reader cannot reliably associate unstructured producer warnings with repetition IDs; inspect issues before relying on affected exports.
- No active stopping, diagnostics branch modifications, merge or GPU jobs. Container cannot resolve github.com for direct clone; new tests not executed yet. Verify locally with `python -m pytest scripts/tests/test_early_stopping.py scripts/tests/test_analyze_early_stopping.py scripts/tests/test_research_export_reader.py -q`. Then run `python scripts/analyze_early_stopping.py --research /path/to/rsnn_research.zip --output /tmp/es_research_v1` on a real export. Real schema v1 conformance and broader grouped uncertainty still pending. Historical v3 missing telemetry cannot be reconstructed.

### Conservative v1 conflict handling

Verified every archive member listed in manifest, including optional members. If the producer marks an apparently exact full-budget repetition ineligible, preserve that rejection across overlapping exports. A legacy unscoped duplicate-journal warning quarantines repetitions from that archive until scoped producer issues are available; this is deliberately conservative, not a claim that every repetition is corrupt. Audit is persisted even when no repetition is eligible. Added corresponding regression test. Tests still require execution on the isolated worktree.

## First producer-generated v1 replay: workstation verification (2026-12-10, 14:51 CET)

User supplied terminal output for early-stopping revision 42cf28b: all 18 targeted pytest cases passed (Python 3.12.3, pytest 9.2.0, 0.27s, one existing Typeguard ast.Str deprecation warning). The actual exporter at 36827fe and `--research` consumer both completed successfully on the active schema-v3 experiment via separate worktree. No active stopping or source modifications.

Manifest reported export_schema_version=1, experiment_id controlled_rsnn_20261210_112212_827979_545064, kind controlled, exported_at 2026-12-10T13:51:05.860347+00:00, observed_epochs 722/810, observed_repetitions 25/27, condition_count 9. Replay printed two exclusions. Exact eligible repetition count and exclusion reasons not independently verified (23 eligible inferred, not asserted); archive not yet received in this conversation. The printed replay summary is user-reported, not independently recomputed.

| Policy (warm-up/patience) | Saved epochs % | Mean regret pp |
|---|---:|---:|
| Full | 0.0 | 0.00 |
| Fixed 10 | 66.7 | 25.38 |
| Fixed 15 | 50.0 | 17.17 |
| Fixed 20 | 33.3 | 7.11 |
| Fixed 24 | 20.0 | 4.22 |
| Fixed 25 | 16.7 | 3.39 |
| Patience 10/10 or 15/10 | 2.5 | 0.00 |
| Dual 10/10 or 15/10 | 0.9 | 0.00 |
| Margin 10/10 or 15/10 | 0.4 | 0.00 |
| Patience 20/8 | 7.0 | 1.50 |
| Dual 20/8 | 4.2 | 1.50 |
| Margin 20/8 | 0.6 | 0.00 |
| Patience 25/5 | 7.5 | 1.25 |
| Dual 25/5 | 3.5 | 0.82 |
| Margin 25/5 | 1.6 | 0.57 |
| Uniform | 0.0 | 0.00 |

The previously zero-regret patience 20/8 candidate now incurs 1.50 pp mean regret. NLL safeguard alone does not reduce this regret, and margin safeguard preserves observed maxima at very small savings. Do not select or enable a policy. Next obtain original rsnn_research.zip (and optional replay.json), preferably a final export when the 27-repetition experiment completes, for independent checksum/source audit, deduplication, false-stop case localization, per-LR/L2/seed regret, NLL/margin opportunity, timing and oracle analysis. These nested snapshots of one experiment are not independent validation. No thresholds changed; no new tests or GPU jobs executed by this agent.

## Independent audit of 14:51 research v1 export

User uploaded rsnn_research.zip and replay.log. Independently inspected archive and reproduced existing policy decisions from exact epoch values (Python analysis, not a second invocation of the repository CLI). All five payload checksums match manifest; 722 unique epoch IDs, 25 observed repetitions, no read issues/exact-conflict flags. Exact full-budget coverage: 23 repetitions/690 NPZ epochs. Exclude fixed_007 seed44 (2 log epochs) and fixed_008 seed43 (30 rounded log epochs, exact history not available). Other two repetitions not observed. All first six conditions complete; highest-LR coverage is 2/1/2 exact repetitions at L2=0/0.001/0.01. No final verified HPO ranking. Validation 120 examples, 20 per class; exact expected accuracy equals selection accuracy; total training loss decomposition maximum absolute residual 2.84e-14.

| Policy (warmup/patience) | Saved epochs /690 | Mean regret pp | Early stops | False stops (any regret) | Max regret pp |
|---|---:|---:|---:|---:|---:|
| Fixed 10 | 460 | 25.3804 | 23 | 23 | 47.50 |
| Fixed 15 | 345 | 17.1697 | 23 | 21 | 34.72 |
| Fixed 20 | 230 | 7.1063 | 23 | 19 | 27.19 |
| Fixed 24 | 138 | 4.2180 | 23 | 17 | 15.14 |
| Fixed 25 | 115 | 3.3877 | 23 | 16 | 14.58 |
| Patience 10/10 or 15/10 | 17 | 0 | 4 | 0 | 0 |
| Dual 10/10 or 15/10 | 6 | 0 | 3 | 0 | 0 |
| Margin 10/10 or 15/10 | 3 | 0 | 1 | 0 | 0 |
| Patience 20/8 | 48 | 1.4994 | 7 | 3 | 27.19 |
| Dual 20/8 | 29 | 1.4994 | 6 | 3 | 27.19 |
| Margin 20/8 | 4 | 0 | 1 | 0 | 0 |
| Patience 25/5 | 52 | 1.2470 | 13 | 7 | 7.36 |
| Dual 25/5 | 24 | 0.8182 | 8 | 5 | 6.94 |
| Margin 25/5 | 11 | 0.5676 | 3 | 2 | 6.94 |
| Uniform | 0 | 0 | 0 | 0 | 0 |

Zero-regret first-best oracle 98/690 (14.20%); 16/23 first achieve best after epoch25. At LR0.01, all three strong-L2 seeds achieve first best at epoch30. Highest LR five eligible runs all first best at epoch28 or30 (best 56.81%,78.33%,80.42%,84.03%,73.19% respectively); no evidence of fully uniform trajectories. Do not infer the remaining four repetitions' outcomes.

Critical new regression: fixed_007 seed43, LR0.07944159/L2=0, patience20/8 and dual20/8 stop at20, prefix best51.1389% at12, full best78.3333% at28 (27.1944 pp regret). Adjacent three-epoch median validation NLL change +0.10112, online NLL +0.02018 (worsening), mean margin +5.425, median margin +1, expected accuracy median change +4 pp. Margin safeguard protects this case. Class G accuracy rises 0% to85% between retained/full selected checkpoints; positive-margin fraction at epoch20/28 40.83%/77.5%, mean margin 24.342/15.1 (decreases despite better accuracy); ties 24.17%/1.67%. Shows mean margin magnitude alone is not consistent with fraction of samples correctly separated. No inference of causal LR effect. Two other patience20/8 failures fixed_005 seed44 stop20 best26 regret4.3056 pp and fixed_006 seed44 stop27 best30 regret2.9861 pp; dual shifts latter stop to28 without reducing accuracy regret. Margin20/8 stops only fixed_004 seed44 at26, no accuracy/NLL opportunity regret, margin opportunity 0.04167. Margin25/5 still misses fixed_006 seed42/43 late recovery.

Patience20/8 saved epochs by LR 20/18/10, mean regrets 0/0.8102/5.4389 pp (9/9/5 reps). Timing: 667/690 exact epochs have log_interval estimates (first epoch per repetition missing); total known 60505.132s. Patience20/8 skips estimated 70.44 worker minutes with regret, dual20/8 42.65 min with same regret, margin20/8 5.35 min, patience10/10 24.56 min zero observed accuracy regret. Not measured GPU time or makespan. Patience10/10 still misses mean best NLL opportunity 0.0383 and mean margin opportunity 0.1054 over all 23. No measured schema-v4 timing.

Conclusion: retain full budget for present successful configurations; no candidate meets combined utility and reliability objectives. Current pilot cannot establish early detection of failed learning, especially with no fully uniform trajectories. Next complete 27-repetition snapshot and characterize lower-tail/positive-margin/per-class trends, persistence and learning-rate schedule phase; optional online NLL safeguard not sufficient alone. Keep exploratory analysis separate from a frozen prospective validation set. No tuning to rescue individual examples, no active policy, no new training or runtime code changes. All findings are descriptive on overlapping same-run subsets; GPU/seed and LR/L2 confounds remain. 
