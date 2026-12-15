# RSNN research follow-up — progress tracker

**Baseline:** PR #12 merged into main at `608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7` on 2026-12-10. Exact PR head `0ed36edd25cb7c8438eac35affe22256fe6c5d43` passed [Health Check 111](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/48554571976).

Previous implementation and scientific evidence: [diagnostics plan](rsnn_metric_diagnostics_plan.md). Exchange contract: [research export schema](research_export_schema.md). Early-stopping design, replay and implementation remain on `feature/rsnn-early-stopping`; coordinate changes, do not implement a stopping policy here.

## Scope and guardrails

- Preserve objective, optimizer, quantizer, validation-only checkpoint selection, HPO training-evaluation interval 0, research interval 5.
- Preserve original completed grid artifacts; never modify a running benchmark/training checkout (including queued conditions) or launch competing GPU jobs. Use isolated analysis tooling/worktrees.
- Full-budget learning curves and reproducible matched-seed comparisons precede new hyperparameter recommendations. No test metrics in research/HPO selection exports or analyses.
- No additional expensive instrumentation enabled by default. Obtain approval for new GPU runs and gradient passes.
- Track work by explicit status: planned, proposed (decision needed), implemented (verification pending), verified, or blocked. Record evidence and commit/CI for completion; a passed synthetic CPU suite is not a GPU benchmark.

## Tracker

For current priorities and dependency groups see [the E/I/N forward queue](rsnn_research_work_groups.md). The dated input-channel clarification there supersedes earlier ambiguous indexing caveats.

| ID | Priority | Status | Work item / acceptance criteria |
|---|---|---|---|
| R01 | P0 | Verified; final analysis complete | Complete six-class pilot analysis using final standardized ZIP; verify checksums, identities, 27 full histories, coverage, objective and loss decomposition; report matched-seed/LR/L2 contrasts, uncertainty, selected vs final metrics, per-class margins, activity, late learning and GPU confounding. |
| R02 | P0 | Controlled archives verified; adapter coordination open | Coordinate export adapter with early-stopping agent; agree schema v1 and source/completeness rules, validate real historical and live archives; reconcile overlapping snapshots by epoch ID and report exact conflicts. |
| R03 | P0 | Planned | Harden research export provenance/status and compatibility gaps: historical NNI manager/SQLite metadata where practical, stable scope across trial/group exports, content-addressed dataset identity if cost permits, robust corrupt/partial records, missing fields; explicit allowlists and no source-directory writes. |
| R04 | P1 | Complete for initial matched benchmark; repeat optional | Benchmark train-evaluation intervals 0/1/5 on matched settings; confirm no changed seeded optimization/selection and report measured time/overhead by phase; use identical GPU and concurrency. |
| R05 | P1 | Initial concurrency and telemetry rounds verified; precise overhead/repeat pending | Benchmark scheduler concurrency and optional weight telemetry overhead using matched workload; measure aggregate epochs/min, worker time, makespan, temperature, memory, CPU/load and actual telemetry costs. No benchmark before active grid finishes and user approval. |
| R06 | P1 | CPU and real-GPU smoke verified; adapter agreement pending | Opt-in sample capture and linked companion export/analysis; verify stable split-scoped IDs, exact aggregate agreement, no extra forwards or test data, unchanged optimization, real workload cost and consumer agreement. See [sample contract](validation_sample_schema.md). |
| R07 | P1 | Weekend analysis locally validated; persistent copy verified; exploratory findings documented; indexing impact pending | Audit current hidden activity penalties; compare both coefficients on matched hardware including neither/L1-only/L2-only controls; prioritize accuracy versus total hidden+output spikes, then compare alternative aggregation/objectives if justified. See [efficiency research plan](rsnn_efficiency_research_plan.md). |
| R08 | P2 | Verified CPU and full-budget real-GPU paired experiment; initial timing/resource evidence complete | Sparse opt-in BPTT component gradients and alignment on master weights, compare component sum to original backward; measure overhead/memory on GPU. See [gradient diagnostics](gradient_diagnostics.md). No e-prop decomposition. |
| R09 | P2 | Proposed | Investigate regularization schedules only after full pilot/gradient evidence and an agreed scientific question. |
| R10 | P0 | Documentation audit complete; ongoing regression and handover | Regression/CI and documentation; verify final head for each implementation, record decisions, limitations, and handovers. |

## Current pilot — 2026-12-10 14:18:47 CET

User-provided `rsnn_research_20261210_141847.zip` (schema v1). Verified all five payload SHA-256 checksums against manifest; issues.json empty. 635/810 observed epochs (78.4%); 600 exact NPZ epochs, 35 rounded-log epochs; 23 observed repetitions, 20 exact full-budget repetitions. First six conditions succeeded (18 repetitions); fixed_007 has 38 epochs, fixed_008 36, fixed_009 21. The two former have completed seed 42. The high-LR grid is still incomplete. Epoch timing provenance: 612 log_interval, 23 unavailable; no measured epoch durations in this schema-v3 run. Do not equate reported latest validation with mean-of-seed-max objective. Earlier interim findings remain in the diagnostics plan. The archive is not committed to the repository.

## Decisions and outstanding approvals

- PR #12 is a merged, CI-verified implementation baseline, not a declaration that all research hypotheses are validated.
- Follow-up PR remains draft while pilot analysis, real-data export/adapter checks and benchmark design proceed.
- Early-stopping agent should integrate main at its discretion, verify its own branch and continue independent work. Do not change that branch on its behalf.
- Final snapshot and scientific analysis pending; actual GPU benchmarking, per-sample artifact design, and additional gradient passes need further evidence/approval.


## Prepared analysis and benchmark planning — 2026-12-10

R01: `scripts/analyze_controlled_rsnn.py` consumes one controlled research schema-v1 ZIP, verifies all payload checksums, identity and count consistency, recomputes exact full-budget eligibility, verifies expected accuracy against the per-class weighted mean and checks loss decomposition at every accepted epoch. It produces selected (last validation maximum) and final checkpoint metrics, first-best epoch, per-class tables, exact epoch curves, and within-LR L2 / within-L2 LR seed-matched differences with descriptive mean, SD and range. Cross-GPU or unknown-device pairs are flagged. No test outcomes or retrospective stopping policy. Incomplete archives require `--allow-incomplete` and never produce an overall ranking. A complete-grid objective is recomputed from per-seed validation maxima; the historical export does not independently include the scheduler objective, so the script cannot cross-check that stored value. Optional missing metrics remain unavailable.

The existing 14:18 archive was independently checked against the analyzer's required fields: 20 exact full-budget repetitions, 600 epochs, all required class and loss checks satisfied, maximum loss residual 2.84e-14, mean absolute fixed-weight/online training accuracy difference 2.51 pp. This was an independent local archive check, not execution of the new repository script. The partial grid is not a basis for a final ranking.

R04/R05: `scripts/plan_rsnn_benchmarks.py` generates proposed commands only; it never starts a subprocess. Cadence arms 0/1/5 and telemetry enabled use one identical condition on one GPU. Concurrency arms use the same nine-condition workload with 1+1, 2+2, 4+2 and optional 5+3 slots. Default six epochs (one seed) cover an interval-5 evaluation and the last epoch; all eight arms total 240 epochs, so stage the work rather than running everything. A short timing pilot does not establish full-length trajectory equivalence. Repeated/interleaved arms, background-load control and measured full-grid makespan are necessary. GPU benchmark execution remains unapproved.

### Safe execution from the active checkout (read-only)

```bash
git fetch origin
git show origin/feature/rsnn-research-followup:scripts/analyze_controlled_rsnn.py > /tmp/analyze_controlled_rsnn.py
git show origin/feature/rsnn-research-followup:scripts/plan_rsnn_benchmarks.py > /tmp/plan_rsnn_benchmarks.py
RUN=results/controlled_rsnn_20261210_112212_827979_545064
ZIP=/tmp/rsnn_research_$(date +%Y%m%d_%H%M%S).zip
python /tmp/monitor_controlled_rsnn.py "$RUN" --research-zip "$ZIP"
OUT=/tmp/rsnn_final_analysis_$(date +%Y%m%d_%H%M%S)
python /tmp/analyze_controlled_rsnn.py "$ZIP" --output "$OUT"
zip -j "${OUT}.zip" "$OUT"/*.csv "$OUT"/summary.json
python /tmp/plan_rsnn_benchmarks.py --output /tmp/rsnn_benchmark_plan.json
```

Keep the original ZIP as the canonical input. Use `--allow-incomplete` only for an explicitly preliminary analysis. The output folder must be new. The benchmark planner's output file must be new too. After approval, execute selected benchmark commands from a verified clean checkout of the merged/new code (not the older active experiment checkout), with identical dataset and matched environmental conditions. Tests added for checksums, duplicate identities, ties, completeness, paired contrasts and safe plan generation; fresh CI verification pending.


## Real-data analyzer verification and benchmark plan — 2026-12-10 14:45:43 CET

User executed the standalone exporter/analyzer and planner without altering the active checkout. Reviewed both `rsnn_research_20261210_144543.zip` and `rsnn_analysis_20261210_144543.zip`. All five payload checksums match, 708 unique epoch identities, 630 exact NPZ epochs (21 complete repetitions), 78 rounded-log epochs (three incomplete repetitions). No export issues. Independently recomputed all 21 selected epochs and selected/final accuracies; agreement to 5.55e-17, per-class weighted validation accuracy residual <= 2.22e-16, total training loss decomposition residual <= 2.84e-14. No overall ranking emitted, as intended. R01 analysis script verified on this real incomplete grid; final-grid execution and scientific conclusions pending. R02 archive format verified locally; early-stopping adapter acceptance remains separate. Health Check 117 passed on `3af061dbf1cbd9930505c3ba540e93c393be1820` ([run](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/48556842314)).

| LR | L2=0 | L2=.001 | L2=.01 | Exact seeds |
|---|---:|---:|---:|---|
| .00191660247 | 46.06% | 43.80% | 38.13% | 42,43,44 |
| .01 | 75.19% | 76.06% | 74.21% | 42,43,44 |
| .07944159 | 56.81% | 80.42% | 84.03% | 42 only |

Values are means of per-seed best expected validation accuracy. At LR=.01 moderate L2 lowers mean final hidden activity by 18.6%, strong L2 by 54.9%; strong L2 yields final accuracy 74.21% versus 71.90% for zero L2, though mean selected accuracy is 0.97 pp lower. Seed 44 benefits from strong L2 while seeds 42/43 do not on selected accuracy. At highest LR, seed 42 final activity 144.39/43.46/11.55 spikes per neuron per sample and validation NLL 1.488/1.185/.463 for increasing L2. This suggests an LR/L2 interaction, not a proven optimal coefficient. Strong L2 vs zero involves GPU mismatch. Incomplete seed 43 rounded latest accuracy 78.33% / 70.56% / 64.86% at epochs 28/26/24, respectively, reinforces the need for all seeds and matched budgets. L2=0 still has L1. Across 630 exact epochs, mean absolute fixed-weight vs online training accuracy difference 2.634 pp, signed +1.030 pp, 90th percentile absolute 5.677 pp, max 19.286 pp. No test outcomes analyzed.

R04/R05: user-generated benchmark plan confirms eight proposed arms, 240 epochs if all executed, status PROPOSED_NOT_LAUNCHED. Recommend cadence/telemetry (24 epochs for one pass of four arms) first, sequential on GPU1 after pilot completion and explicit approval. Use pinned clean new-code checkout and actual encoded dataset path from original plan; record background load and temperatures, preserve validation trajectories and phase timings. Repeated/interleaved arms needed for reliable runtime estimates; concurrency plan optional and deferred until reviewing initial savings. No benchmarks launched.


## Sequential benchmark orchestration — 2026-12-10

R04/R05: `scripts/run_rsnn_benchmarks.py` consumes the existing proposed benchmark plan, validates the requested arm definitions against the controlled runner and completed pilot, substitutes the actual original encoded dataset path, and requires a pinned clean worktree. No shell evaluation of plan commands. Default preview does not launch anything. `--execute` is the explicit launch switch; pilot scheduler status and all planned condition statuses must be SUCCEEDED. GPU preflight checks numeric device availability and PCI ordering without altering GPU settings. Dataset SHA-256, Git revision, device inventory, timestamps and sampled nvidia-smi/host load context are recorded. The dataset stat is checked between arms. No GPU reservation or detection of all possible background activity is claimed; inspect the workstation before launching. No benchmark was launched by the agent.

Default `--stage cadence` runs the four single-GPU arms sequentially (24 epochs for the existing plan). `--stage concurrency` runs 1+1, 2+2, 4+2 (162 epochs); only explicit `--include-5-3` adds 54 epochs. `--stage all` combines these, excluding 5+3 by default. `--rounds 2` repeats arms in reverse order in the second round; a single round is a preliminary measurement. No concurrent benchmark arms. Each scheduler owns its worker groups; interrupt stops the current scheduler and asks it to clean up its workers, then no later arms launch. Failures preserve partial reports and do not silently retry. Use normal Ctrl-C/SIGTERM, not SIGKILL; abrupt process termination may prevent cleanup/report creation.

Per arm: scheduler.log (local only), gpu_samples.jsonl, standardized research.zip. Verify executed plan, exact full budget, no export issues, measured epoch timing, expected evaluation cadence, pinned clean artifact provenance and enabled telemetry. Report scheduler makespan, aggregate epochs/min, summed worker seconds, measured epoch/optimization/train-evaluation/validation sums and means, and matched cadence/telemetry trajectory deltas. Epoch timings are host wall time; summed durations are not parallel makespan. Weight-telemetry comparisons are relative to interval 0; compare only same split/revision and GPU, inspect deltas rather than assume deterministic GPU behavior. Reports record the median/min/max throughput across completed rounds.

Consolidated benchmark_report.zip includes manifest, CSV, JSON results and summary, GPU samples and per-arm validation/training-only research archives. Raw scheduler/worker logs and test outcomes are not exported. GPU process observations may contain local process names/PIDs; review before sharing externally. Results from benchmark training are separate from the scientific pilot.

### Workstation launch instructions (after the original experiment has finished)

From the original repository, fetch the branch, use its reviewed/CI-verified exact commit as BENCH_SHA, and create a fresh detached worktree. Do not switch or update the original checkout. Reuse the same Python environment, no dependency installation.

```bash
ROOT="$PWD"
PILOT="$ROOT/results/controlled_rsnn_20261210_112212_827979_545064"
git fetch origin
BENCH_SHA=$(git rev-parse origin/feature/rsnn-research-followup)
WORKTREE="/tmp/rsnn_benchmark_worktree_${BENCH_SHA:0:8}"
git worktree add --detach "$WORKTREE" "$BENCH_SHA"
cd "$WORKTREE"
OUT="/tmp/rsnn_benchmarks_$(date +%Y%m%d_%H%M%S)"
python scripts/run_rsnn_benchmarks.py /tmp/rsnn_benchmark_plan.json \
  --pilot-run "$PILOT" --expected-commit "$BENCH_SHA" --output "$OUT" --stage cadence
# Inspect the preview. Only after verifying completion, resources, and CI:
python scripts/run_rsnn_benchmarks.py /tmp/rsnn_benchmark_plan.json \
  --pilot-run "$PILOT" --expected-commit "$BENCH_SHA" --output "$OUT" --stage cadence --execute
```

Run in a dedicated tmux session. Leave concurrency tests until cadence/telemetry output has been reviewed. The worktree contains benchmark artifacts under ignored results/logs directories; do not remove it before preserving required artifacts. Send benchmark_report.zip for analysis. Tests added for no-launch preview, dataset substitution, pilot completion, arm mismatch, rounds, partial-report preservation. Actual GPU execution remains unverified. Fresh CI must be checked before launching.


### Legacy pilot preflight correction — 2026-12-10

The user's completed schema-v3 pilot reported 810/810 epochs and all nine conditions SUCCEEDED at 15:31:41. Its original scheduler revision `7d5af29b814c49e1ca14168156220e1c0796e394` predates scheduler_timing.json, as verified in the historical runner source. The first benchmark preview on `19f784ea` stopped before launching anything because the preflight required that newer file.

The preflight now accepts a missing scheduler timing file only for schema v3, with all planned condition statuses SUCCEEDED, a matching final validation ranking, all planned exact full-budget histories and seeds, no monitor issues, and recomputed per-condition validation objectives agreeing with scheduler results. A present timing file must still say SUCCEEDED; missing timing for schema v4 is rejected. No synthetic timing or modification of pilot artifacts. Regression tests cover the legacy success case and seven rejection cases. The benchmark worktree must be advanced to the corrected, CI-verified revision before retrying preview. Actual GPU execution has not yet started.


## Final scientific pilot — 2026-12-10 15:33 CET

Canonical user archives: `rsnn_research_final_20261210_153300.zip`, `rsnn_analysis_final_20261210_153300.zip` (not committed). Export timestamp 14:33:01 UTC. All five SHA-256 payload checksums match, 810 unique epoch IDs, 27 contiguous full-budget repetitions, all exact NPZ validation values, no conflicts or issues. Independently recomputed all selected epochs and selected/final validation accuracies; CSV agreement to 5.55e-17. Maximum loss decomposition residual 2.84e-14. All validation epochs contain 20 examples per class (120 total). Historical schema v3: split seed is known from the plan, split fingerprints and runtime revision are not recorded per repetition; no measured epoch phase timing. 783 log-interval estimates, 27 unavailable, actual scheduler makespan unavailable. No test outcomes analyzed.

### Results (three seeds, 42/43/44; L1=.0015, so L2=0 is not unregularized)

| Condition | LR | L2 | Selected mean % | Seed SD pp | Final mean % | Final hidden spikes/neuron/sample | Final validation NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| 001 | .0019166 | 0 | 46.06 | 4.86 | 40.35 | 36.89 | 2.059 |
| 002 | .0019166 | .001 | 43.80 | 4.67 | 41.03 | 34.76 | 1.920 |
| 003 | .0019166 | .01 | 38.13 | .90 | 31.67 | 24.13 | 1.965 |
| 004 | .01 | 0 | 75.19 | 10.27 | 71.90 | 50.68 | 1.267 |
| 005 | .01 | .001 | 76.06 | 11.06 | 74.40 | 41.26 | .918 |
| 006 | .01 | .01 | 74.21 | 3.48 | 74.21 | 22.88 | .876 |
| 007 | .07944159 | 0 | 65.56 | 11.32 | 60.51 | 87.66 | 1.579 |
| 008 | .07944159 | .001 | 76.20 | 9.93 | 74.81 | 37.32 | .998 |
| 009 | .07944159 | .01 | 79.91 | 5.86 | 79.17 | 11.77 | .569 |

Objective = mean of each seed's maximum expected validation accuracy; last maximum selected. Ranking 009,008,005,004,006,007,001,002,003. Condition 009 is the sole observed mean accuracy/hidden-activity Pareto optimum at both selected and final epochs. High-LR .001 vs 0 L2: paired best accuracy gains +23.61,+5.00,+3.33 pp (same GPU1). High-LR .01 vs 0: +27.22,-5.14,+20.97 pp (GPU0 vs GPU1 confound); .01 vs .001: +3.61,-10.14,+17.64 pp. Thus strong LR/L2 interaction, not uniform improvement across seeds. At lower LR .01 vs 0 L2 effects -7.94 pp and -.97 pp respectively. Condition 009 best accuracy by seed 84.03/73.19/82.50%, final 83.47/73.19/80.83%; final activity 11.55/12.17/11.59, very consistent. Compared with 007 final activity down 86.57%, final accuracy up 18.66 pp; versus 008 activity down 68.46%. Activity is not energy. Three seeds on one split are descriptive, not independent generalization evidence.

### Class separation and learning dynamics

009 final expected per-class accuracy G/H/I/J/K/L = 76.39/68.06/70.83/67.22/100/92.50%, mean margins 2.37/2.37/1.58/2.95/41.90/6.53. At selected checkpoints accuracy = 92.50/60.56/72.50/54.72/100/99.17%; J improves at final epoch despite small overall accuracy drop. K dominates the overall mean margin; do not optimize mean margin alone. In seed 43 final H=42.5%, J=51.67%; investigate difficult examples without inferring which wrong class wins (no confusion matrix or per-sample telemetry in v3). 009 final mean true-class output score 34.02, strongest competitor 24.41, average incorrect 13.32, positive margin fraction 74.72%, tie fraction 10.83%, zero output silence. 007 has larger selected mean margin (14.34 vs 11.54) yet lower accuracy and higher NLL; raw margin alone is not a robust selection objective.

009 final training loss components classification .6582, weighted L1 .0172, weighted L2 3.0916, total 3.7670. Weighted L2 ~82.1% of total, not a gradient dominance measurement. Across 810 epochs absolute fixed-vs-online accuracy gap mean 3.095 pp, p90 7.243 pp, maximum 22.22 pp, signed mean +1.104 pp; keep metrics distinct. First best after epoch 15/20/25 for 25/22/18 of 27 reps. 009 first best epochs 28/30/22; mean accuracy at epochs 15/20/25/30 = 58.75/76.06/71.57/79.17%. Transient regressions occur; share canonical archive with early-stopping workstream, no stopping policy selected here.

### Next scientific decision and parallel benchmark

Prioritize matched-hardware replication of high-LR regularization effects before increasing search size. Consider LR .03/.07944/.12 and L2 .001/.003/.01/.02 as a candidate design, not an approved launch; preserve same split/seed and budget for replication, use a longer-budget separate arm if studying late learning. Evaluate accuracy, activity, per-class margins and NLL, and define acceptance before launching. Smaller L2 exploration at low LR is lower priority given final evidence. R06 optional per-sample diagnostics and R08 gradient decomposition still require design agreement; do not infer gradient dominance from loss magnitude.

User launched cadence/telemetry benchmark in a detached worktree at `80dbb38358beccc59e3185014e793d22ae545029`; [Health Check](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/48569887133) passed. Preflight verified legacy final ranking, exact histories and objectives, original dataset path; first arm started at 15:36:59. Four sequential arms, 24 epochs, GPU1. Output `/tmp/rsnn_benchmarks_20261210_153659`. No first-arm completion yet verified. Do not update that worktree until benchmark finishes. No new GPU runs launched by this analysis.


## First GPU benchmark round — completed 2026-12-10 16:01 CET; reviewed 2026-12-11

User-provided benchmark_report.zip: summary SUCCEEDED, 4/4 arms, 24/24 exact epochs. Independently verified all nested research ZIP payload checksums, no issues, equal split fingerprint and pinned revision `80dbb38358beccc59e3185014e793d22ae545029`. All six expected validation accuracies and total training losses are exactly identical across the four arms. Single seed 42, GPU1 (Quadro RTX 6000), LR .01, L2 .001, six epochs. Fixed evaluation mask matches plan (0, 6, 2, 0 evaluations). All arms completed at 15:01:17 UTC.

| Arm | Scheduler seconds | Epochs/min | Epoch core mean s | Optimization sum s | Fixed train eval sum s | Validation sum s |
|---|---:|---:|---:|---:|---:|---:|
| interval 0 | 261.075 | 1.379 | 38.186 | 198.338 | 0 | 30.626 |
| interval 1 | 365.106 | .986 | 55.356 | 201.490 | 100.871 | 29.641 |
| interval 5 | 282.080 | 1.276 | 41.382 | 191.365 | 30.097 | 26.712 |
| interval 0 + telemetry | 240.067 | 1.500 | 34.761 | 181.394 | 0 | 26.992 |

Interval 0 saves 28.49% scheduler time vs interval 1 (1.398x throughput); interval 5 saves 22.74%. Fixed train evaluation averaged 16.81 s/evaluation at interval 1 and 15.05 s/evaluation at interval 5. Final selected-model evaluation remains separate. Enabled telemetry arm was 8.05% faster in elapsed time than interval 0, but its optimization time was also lower by 8.54%; this is not evidence that telemetry accelerates training, nor a precise overhead estimate. One sequential round, order effects and GPU/CPU variability remain; recommend a reversed-order repeat before claiming overhead. Observed GPU1 peak memory 1365 MiB, peak temperature 74 C; simulator remained present on both GPUs (sampled 3548 MiB GPU0, 92 MiB GPU1). Samples are not continuous utilization/energy measurements.

Effective quantized weight changed fractions from epoch 1 to 6: input 82.29% to 40.97%, recurrent 72.22% to 20.83%, output 76.39% to 37.50%; epoch 1 relative to initialization, subsequent epochs relative to previous epoch. Telemetry real-GPU collection verified; no inference about convergence or stopping from these short trajectories. Keep HPO interval 0, research interval 5. R04/R05 first round verified, repeated timing and concurrency pending. No new GPU runs launched or worktree altered by agent.


## User-facing documentation audit — 2026-12-11

Added [RSNN research guide](RSNN_RESEARCH_GUIDE.md) (scientific design, safe isolated execution, monitoring, portable export, strict analysis, interpretation, worked pilot example, staged benchmark instructions) and [metrics/variable reference](RSNN_METRICS.md) (score definitions, exact ties and expected correctness, checkpoint selection, online versus fixed-weight accuracy, normalized L2 and separate loss terms, class/lower-tail diagnostics, optional weight telemetry, timing and provenance, historical schema compatibility). README now links both, includes the new CLI flags and artifacts, current analyzer/orchestrator and verified cadence evidence. Developer guide corrects the stale claim of test-based selection without validation and documents regression invariants; export contract uses portable revision/run examples and links the current consumers. These are documentation-only changes. No new GPU launch or update of the pinned benchmark worktree.

User reported that the concurrency benchmark is running (1+1 arm, 10/54 epochs at 08:52:21 CET, one worker on each GPU). Concurrency performance and ranking remain pending the completed report. Documentation deliberately does not prescribe a best slot configuration or treat the first single-seed cadence round as a universal speedup.


## PR checklist synchronization — 2026-12-11

R01 and the initial R04 matched benchmark meet their scoped acceptance criteria. Additional cadence repetitions would strengthen the timing estimate but are not required to mark the initial measurement complete. R02 controlled archive validation, R05 telemetry collection/trajectory equivalence, and R10 user-facing documentation are completed submilestones; their parent tasks remain open for adapter integration, precise telemetry overhead/concurrency evaluation, and ongoing regression/handover respectively. R07 has a revised candidate design based on the completed pilot, not an approved follow-up launch. R03/R06/R08/R09 remain open. The last reported concurrency state is 1+1 running, 10/54 epochs, not a finished benchmark. Health Check [48741000982](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/48741000982) succeeded on documentation head `cb5123424ec113fde5c768654752e6b2fa7d9905`. This synchronization is documentation-only; its own CI is pending. Keep PR #13 draft and the active benchmark checkout pinned. Update the PR checklist alongside future tracker milestones.


## Completed GPU concurrency benchmark — 2026-12-11 09:49 CET

User-provided concurrency benchmark_report(1).zip (local run `/tmp/rsnn_concurrency_20261211_084724`). Summary SUCCEEDED, four arms, 216/216 unique exact NPZ epochs, 36/36 exact full-budget repetitions, no issues, all nested archive payload checksums independently verified. All epochs have measured timing, one split fingerprint, seed 42, clean pinned revision `80dbb38358beccc59e3185014e793d22ae545029`, interval 0, nine LR/L2 conditions per arm. Dataset SHA-256 recorded by orchestration; source dataset bytes not rehashed during offline analysis. Total scheduler elapsed time 60.75 min. No test outcomes analyzed.

| Slots GPU0+GPU1 | Wall min | Epochs/min | Speedup vs 1+1 | Mean epoch core s | Summed worker s | Peak VRAM GPU0/GPU1 MiB | Peak temp GPU0/GPU1 C |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1+1 | 20.798 | 2.596 | 1.000 | 37.09 | 2288.71 | 4794/1249 | 78/70 |
| 2+2 | 14.664 | 3.683 | 1.418 | 49.68 | 3043.53 | 5987/2399 | 83/74 |
| 4+2 | 12.904 | 4.185 | 1.612 | 61.03 | 3716.67 | 8372/2399 | 84/74 |
| 5+3 | 12.379 | 4.362 | 1.680 | 76.92 | 4656.43 | 9563/3547 | 84/76 |

GPU0 A6000 49140 MiB, GPU1 Quadro RTX 6000 23040 MiB. Mean epoch core by GPU at 1+1: 36.30/38.07 s; 2+2: 44.22/56.50; 4+2: 64.79/56.34; 5+3: 86.40/65.09. Sampled median GPU utilization (%) respectively 20.5/16.5, 98/99, 99/99, 99/100. Samples counts 64/45/40/38 per GPU by arm; observed max worker process counts match slot capacities. Simulator allocation constant 3548/92 MiB throughout sampled observations. Mean sampled one-minute CPU load 5.62, 8.26, 8.65, 9.92. High sampled utilization and ample VRAM suggest diminishing compute/other shared-resource returns, not memory-capacity exhaustion; no definitive bottleneck or thermal-throttle diagnosis from these samples. No integrated energy measurement.

Independently matched each arm's 54 epochs to baseline by condition/epoch (all seed 42). Every recorded validation and online classification diagnostic, training loss/component/raw penalty and accuracy is exactly equal across arms; for each comparison 42 epochs share GPU and 12 change GPU. Max validation and training loss deltas zero, including cross-GPU pairs. Loss decomposition max residual 2.84e-14. This is measured metric equivalence, not proof of bitwise weight equality or general determinism.

5+3 is the measured fastest arm (+68.0% throughput, -40.5% elapsed time vs 1+1). The marginal increase over 4+2 is only +4.24% throughput, -4.07% wall time (31.51 s per 54 epochs). 4+2 achieves 95.93% of fastest measured throughput with two fewer workers, lower per-condition latency and lower observed peak VRAM. Provisional recommendation: use 4+2 for routine comparable workloads, or 5+3 if maximizing measured throughput and resource conditions permit. Do not change global defaults based on one sequential round. Repeat reversed order if precision or choosing a permanent concurrency setting matters; use a larger representative workload if extrapolating to longer HPO. All arms complete; no new run launched. R05 initial concurrency study complete; repeated telemetry overhead/near-tie verification optional pending decision. R07 next scientific design still requires user agreement and matched-hardware controls.


## R06 opt-in validation sample instrumentation — 2026-12-11

User approved continuing with R06 after initial concurrency analysis. Design choice: do not expand the strict six-member aggregate ZIP; add a separately versioned validation-only companion bound to the exact aggregate ZIP SHA-256 and canonical epoch IDs. This minimizes risk to early-stopping adapters. Stable sample identity is split fingerprint plus filtered dataset index, stored only on the validation dataset in loader order. No original sensor traces, training/test sample IDs or test outcomes. The companion retains full score vectors, expected correctness, true class, margin, NLL and hidden activity; exact maximum tie sets and fractional expected confusion are reconstructable without discrete draws.

Implementation: opt-in `--validation-samples` for controlled and ordinary expected-accuracy training (backend override also available, no HPO launcher/default change). Reuse detached validation collector, concatenate score vectors into its existing host transfer, write one flushed strict-JSON record per epoch. No extra inference/optimizer update/RNG draws. Local sidecars may be incomplete on interruption; initial strict export is intentionally restricted to complete controlled BPTT grids with all sample epochs. E-prop local capture is supported by shared evaluator/writer but not the initial controlled companion analysis. `scripts/analyze_validation_samples.py export/analyze` validates aggregate checksums/coverage and sample/aggregate consistency, stable membership and exact ties; outputs persistence, selected/final, expected confusion and across-seed sample CSVs. See [companion contract and commands](validation_sample_schema.md). Added README, metrics, research guide, developer guide and aggregate contract links.

Tests: synthetic noncontiguous ties, silent output, unequal batches, detached exact score capture, expected-mode forward/RNG equivalence for BPTT/e-prop, exclusive journal and validation-only scope, malformed/missing/duplicate/mismatched companion records, fractional confusion, opt-in CLI, actual seeded CPU BPTT optimization/checkpoint equivalence. [Health Check 48750066592](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/48750066592) passed on `ee5e99265f3cf5ae3721ac19ba8e13bc9df7d348`; [48750150030](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/48750150030) passed on `08f7f00e7f8ac688738733f2cabc332146ab8b71` including across-seed analysis. Additional actual synthetic-data loader/backend integration checks passed on `e2fd017407344416dd5ba7680587bd7fb28b0840` ([Health Check 48750623642](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/48750623642), full Python 3.11 suite). Concurrency documentation head `37dea915bb0e05c9a6fa9a90bb6f89c5a979ef49` passed [48748855008](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/48748855008).

Next verification: after latest CI passes and user approves launch, compare two sequential six-epoch controlled runs at LR .01/L2 .001, seed/split 42, GPU1 single slot, same new clean revision, interval 0, with/without sample capture. Check exact learning metrics/identity, measured validation/epoch/scheduler time, journal/companion size, all 720 validation sample observations (if 120 validation samples). Export standard ZIP for both plus sample companion for enabled arm. One timing round does not establish precise overhead. No new workstation training launched by this implementation. Early-stopping branch not modified; handover available in the sample contract, consumer acceptance not confirmed. R06 remains open until real smoke and cross-workstream agreement; R07 large grid and R08 gradient instrumentation still await design/approval.

### R06 GPU smoke handoff

The full CPU suite including the new loader/backend integration is green on `e2fd017407344416dd5ba7680587bd7fb28b0840`. Use that exact code revision in a new detached worktree for the two-arm sequential smoke (off/on; six epochs each). Export both final aggregate ZIPs and the enabled arm's validation-sample companion; strict analysis must succeed before treating the sample capture as verified on the workstation. Compare matched metric trajectories, provenance, validation/epoch/scheduler times, sample coverage and archive sizes. A single round is a functionality check and preliminary timing estimate only. No GPU execution performed by the assistant; workstation operator launches the commands. Keep the existing benchmark checkout unchanged.


## R06 completed real-GPU smoke — 2026-12-11 10:16 CET

User supplied sample_smoke_report.zip and its three separate source archives (off_research.zip, on_research.zip, validation_samples.zip). The nested archives are byte-identical to the individual uploads. Independently verified all payload SHA-256 checksums, companion link to the enabled aggregate ZIP, two SUCCEEDED conditions, 12/12 exact NPZ epochs, two full finalized repetitions and zero export issues. Both ran at clean revision `e2fd017407344416dd5ba7680587bd7fb28b0840`, GPU1 Quadro RTX 6000, seed/split 42, LR .01/L2 .001/L1 .0015, 12 hidden, batch 128, 8-bit, interval 0. Matching stat-v1 dataset identifier and split fingerprint (not an independent dataset-content hash). All recorded training/validation learning metrics are exactly identical; differences are confined to run identity, timestamps, timing and the sample-capture flag. Best epoch 5 (40.4167%), final 38.3333%. GPU weight equality not established by these archives; earlier CPU tests verified selected weights.

| Metric | Capture off | Capture on |
|---|---:|---:|
| Scheduler wall seconds | 250.0849 | 243.0850 |
| Aggregate epochs/min | 1.4395 | 1.48096 |
| Epoch core sum seconds | 216.9709 | 211.8064 |
| Optimization sum seconds | 189.5583 | 183.2324 |
| Validation sum seconds | 27.2896 | 28.4414 |
| Fixed train evaluation sum seconds | 0 | 0 |

Enabled validation took 1.1518 s more across six epochs (+4.22%, +0.1920 s/epoch, about 0.53% of baseline mean epoch core duration). Overall elapsed time fell 2.80%, but optimization was also 3.34% faster. Do not claim a speedup or a precise causal overhead from this single sequential pair. No GPU-resource samples provided for this smoke. Initial measured cost is small relative to training; recommend opt-in for the next controlled scientific grid, not a global/HPO default.

All 720 validation observations (120 unique IDs, 20/class, six epochs) present; stable membership/labels and all sample-to-aggregate identity keys match. Independently recomputed exact uniform-tie correctness, true-class margins, NLL (within numerical tolerance), class counts/accuracy, hidden activity, tie/silence fractions and margin percentiles. Reconstructed expected confusion for selected/final phases agrees with CSV; spot/array checks of persistence and selected/final records agree with raw scores. Across-seed output has seed_count=1 throughout, so cross-seed persistence is not established by this smoke. Companion 15,956 bytes compressed, 61,303 bytes uncompressed JSONL payload (about 22.2 and 85.1 bytes/sample respectively); aggregate off/on ZIPs 10,428/10,405 bytes. Linear extrapolation to 97,200 observations is about 2.15 MB compressed and 8.28 MB JSONL at the same observed ratios, not a guaranteed size. Local journal bytes and additional peak memory not measured.

Illustrative diagnostic, not converged model evidence: at epoch 5, per-class expected accuracy G/H/I/J/K/L = 52.5/0/87.5/5/0/97.5%; at epoch 6 = 82.5/0/35/12.5/0/100%. All 20 K examples assign their expected prediction mass to J at epoch 6; H is also at zero expected accuracy. 39/120 examples have zero expected correctness at all six epochs (I=2, J=17, K=20); 41 never have a unique correct winner, one always does. Final tie fraction 7.5%, silence zero. These observations demonstrate the new analysis capability, not a basis for a universal class difficulty ranking or hyperparameter change.

R06 real-data implementation, smoke, and first runtime/storage measurement complete; adapter acceptance still open. Keep companion optional and aggregate format stable. R08 gradient-component design/approval is the next proposed work before the full R07 grid; no gradient instrumentation or new GPU launch performed here. The monitor ETA display in minutes (exports retain hours) passed [Health Check 48751627920](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/48751627920) on `14ef81e08b05afe72b78b050aee18ffff217279f`. Existing worktrees remain untouched.


## R08 sparse gradient-component instrumentation — 2026-12-11

User approved implementation after successful R06 GPU smoke. Introduced `--gradient-sample-interval N` (0 off, default unchanged), first actual shuffled optimization batch at epoch 1, N multiples and final scheduled epoch. Chosen to avoid extra forwards or a separate sampling RNG. BPTT only; ordinary/controlled and backend programmatic override, no HPO launcher/default change. Measure the actual coefficient-weighted classification, L1 and normalized L2 gradients on trainable master tensors via autograd.grad(retain_graph=True, create_graph=False, allow_unused=True); retain original loss.backward() and Adamax.step() unchanged. Detached float64 norm/cosine reduction, actual total norm and component-sum residual, missing frozen/undefined/unsampled fields, zero disconnected/zero-coefficient components. Zero coefficients skip extra traversals. Up to three extra backward traversals on sampled batches; no raw gradient arrays, test data or new selection rule. Host measurement time includes scalar transfer and can include asynchronous normal backward work; nested in optimization/epoch timing. Memory overhead not established.

New metrics are additive in the existing journal/NPZ/aggregate ZIP, 28 scalar fields including mask/batch/timing, optional cadence provenance. Strict analyzer checks sample mask, norms/cosines and missingness of accepted full-budget histories, exposes gradient columns in curves.csv and coverage/time in summary.json, no ranking change. Updated README, metrics/research/developer guides, export schema and [gradient diagnostics](gradient_diagnostics.md). Existing cadence/concurrency benchmark runner explicitly excludes sample/gradient instrumentation.

[Health Check 48753713055](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/48753713055) passed on `2b45c30e14ca937dd353bf38b0d80f87ddeb3b64`, including unit tests for weighted norms/opposition, zero/unused/frozen terms, sampling cadence, BPTT/e-prop guard, and exact seeded actual Adamax gradients/selected weights for quantized and unquantized CPU BPTT. Extended tests for trainable recurrent matrix, archive allowlist, strict analyzer and latest head CI still require verification. No GPU execution or workstation checkout modification. Proposed GPU verification: matched one-condition six-epoch off/interval-3 pair, GPU1 single slot, LR .01/L2 .001/L1 .0015, same split/seed and interval 0, sample and weight telemetry off. Enabled samples at epochs 1,3,6. Compare learning trajectories and component residuals, measure validation/optimization/grid time, sampled process VRAM/temperature. This does not isolate allocator peak or precise causal timing. Use pinned CI-verified revision before launch. R07 full grid remains pending; R02/R06 adapter agreement remains open.

### R08 approved GPU smoke handoff

Extended CPU CI passed on `adace03b0d57b472691f4dad3548258ea2370dbd` ([48753804490](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/48753804490)). User approved a two-arm sequential real-GPU smoke with LR .07944159, L2 .01, L1 .0015, seed/split 42, six epochs per arm, GPU1 single slot, 12 hidden, batch 128, 8-bit, six classes G–L, interval 0 fixed training evaluation, sample/weight capture enabled in both arms. Gradient interval 0 vs 2 (epochs 1,2,4,6), superseding the earlier proposal. Pin the verified implementation revision in a new detached worktree. Collect final aggregate and sample archives, strict analysis, sampled GPU resource records and dataset content hash. Check exact learning/sample/weight telemetry agreement, sampled norms, residuals, timing and memory. No large grid approved and no workstation execution by assistant; smoke result pending.


## R08 completed 30-epoch matched GPU study — 2026-12-11 11:10 CET

User extended the approved six-epoch smoke to 30 epochs per arm; supplied gradient_smoke_report.zip. Both controlled conditions SUCCEEDED, 60/60 contiguous exact NPZ epochs, zero export issues, 7,200 validation sample observations (120 per epoch, 3,600 per arm), 16/16 gradient samples at epochs 1,2,4,...,30, first batch of 128. Independently verified all nested payload hashes, companion links, split-scoped sample membership and label consistency, score-derived expected correctness, margins, class accuracy, NLL, activity and ties against aggregates. All recorded learning metrics, sample arrays and master/effective weight telemetry exactly match across arms, excluding identities/timing/instrumentation metadata. Same clean revision adace03b0d57b472691f4dad3548258ea2370dbd, GPU1 Quadro RTX 6000, seed/split 42, six classes G–L, LR .07944159, L1 .0015, L2 .01, 12 hidden, batch128, 8bit, interval0, sample and weight telemetry on in both, gradient interval 0/2. Recorded dataset SHA-256 matches prior benchmark (2d55f8bf03043c4f07fd9f16e0631e3b1c0394f3aff800335fb5b6c84a5116c7); original dataset bytes not available for independent rehash. No test outcomes analyzed.

Best validation 84.0278% epoch28; final 83.4722%, NLL .463259, hidden activity 11.5521. Reproduces prior pilot seed42 selected/final accuracy. Epoch6 35.9028%; all 120 validation samples have at least one unique correct winner by epoch20 (74 by epoch6, 99 by10, 100 by15); this does not mean all are correct simultaneously or generalize. Selected per-class G/H/I/J/K/L accuracy 90/76.667/82.5/55/100/100%; final 69.167/91.667/77.5/82.5/100/80%. At selected epoch, J->G expected mass 40%, G->J 10%, H->L 21.667%, I->G 12.5%; at final G->J 24.167%, J->G 17.5%. Final p10/p25 margins -1/+1; final tie fraction 7.5%. Effective changed fractions input/recurrent/output epoch1 85.764/75.694/75%; epoch30 13.542/16.667/30.556%; nonzero movement does not establish convergence or stopping.

Gradient findings: weighted L2 is 84.09% of final mean batch loss (2.565671 / 3.051178), but final first-batch L2/classification norm ratios input/recurrent .5352/.5231. These measurements have different aggregation, so do not equate loss shares with gradient shares. Median ratio over16 input .4683/recurrent .3197; L2 exceeds classification input epochs10,12,14; recurrent2,10,12. Exploratory phase medians (epochs1–6,8–14,16–30) input .4679/1.2158/.3986, recurrent .5498/.9739/.2790. L1/classification median .001189/.001122; L1/L2 cosine median .8976/.8062. Classification/L2 cosine negative 10/16 and 11/16, median -.1402/-.1700. Hidden penalties zero on output weights; corresponding cosines undefined. Maximum component-sum residual absolute 8.915e-13, relative to total norm 3.470e-15. All sampled batches are finite, unsampled fields missing as designed. One first shuffled batch per sampled epoch, one seed and one coefficient combination; no full-epoch gradient, causal phase mechanism, cross-seed robustness or Adamax update dominance established.

| Timing/resource metric | Gradient off | Gradient on |
|---|---:|---:|
| Scheduler seconds | 1100.825 | 1331.877 |
| Epoch core sum seconds | 1068.408 | 1298.090 |
| Optimization sum seconds | 929.380 | 1146.018 |
| Validation sum seconds | 138.303 | 151.268 |
| Aggregate epochs/min | 1.6351 | 1.3515 |
| GPU total sampled peak MiB | 1249 | 1249 |
| GPU samples | 1097 | 1327 |
| GPU sampled mean util % | 37.03 | 39.40 |
| GPU sampled max temp C | 73 | 74 |
| GPU sampled mean power W | 106.53 | 111.21 |

Measured scheduler cost +231.052 s (+20.99%), throughput -17.35%. Instrument measurement sum 136.356 s, mean 8.522 s per sampled batch (range7.819–9.693), about12.39% of baseline scheduler time. Sampled epoch optimization difference184.041 s, nonsampled difference32.597 s; direct instrument timing is included in optimization, not additive. Sequential order, runtime variability and warming confound overhead; no precise causal estimate. GPU sampled peak equal, not allocator peak, transient memory spikes cannot be excluded. No concurrency test with gradient capture. Companion ZIPs off/on 76,389/76,348 bytes. Recommend interval5 (7 sampled batches/30 epochs) for initial R07 grid, retaining sample and weight telemetry; lower measured sampling cost extrapolation ~60s per repetition at current per-sample timing, not a promised runtime. R08 scoped implementation/initial GPU measurement complete; precise repeated timing/allocator and concurrency testing optional if needed before increasing instrumentation load. R07 final grid still pending agreement; recommend high-LR .07944159 with L2 0/.001/.003/.01/.02, three matched seeds and same GPU model for all conditions (450 epochs), no new launch. Consider L1=0 control as separate follow-up; no regularization schedule yet. CI [48754368432](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/48754368432) passed on prior head 00ddc8eace023852895dc316833878b05d8ed8bc.


## R07 revised efficiency-first scientific direction — 2026-12-11

User requested explicit L1/L2 investigation and a final network that maximizes accuracy while minimizing emitted spikes. Reviewed actual hidden_spike_regularizers source: L1 is mean count over batch and hidden neurons (linear total-hidden penalty at fixed H); L2 is mean squared per-neuron batch-mean count = squared overall mean plus across-neuron variance. Neither directly charges output spikes. Do not equate this L2 to squared total-network activity. Reopened the final 810-epoch pilot archive and verified hashes; all scores are output_spike_count, window=0. At high LR .07944159 and L1 .0015, mean final accuracy and hidden+output spikes/sample for L2=0/.001/.01 are 60.51%/2106.76, 74.81%/800.54, 79.17%/241.83 respectively. Strong L2 reduced total spikes 88.52% versus L2=0 (still L1-regularized) and improved accuracy 18.66 pp; output accounts for 41.6% of strong-L2 final spikes. Across nine observed cells .07944159/.01 is the mean accuracy/total-spike Pareto optimum at selected and final epochs. Three paired seeds on one split, GPU confounding remains. Reverified weighted L1/classification gradient ratios .001189/.001122 (input/recurrent) in the 16 sampled batches of the strong-L2 seed42 run; does not establish L1 is unnecessary.

Proposed R07A supersedes prior L2-only 450-epoch design: fixed LR .07944159, L1 0/.0015/.015/.15 crossed with L2 0/.003/.01 (12 cells, 3 seeds, 30 epochs, 1080 epochs, 252 gradient samples at interval5). Add .001/.02 L2 or narrower L1 doses in targeted follow-up. Match hardware, seed/split, dataset SHA-256, architecture and quantization; single-device gradient concurrency requires separate preflight. Compare mean accuracy versus total hidden+output spikes, per-class and sample efficiency tails, margins/NLL/ties/silence and gradient/weight diagnostics. True unregularized control and isolated penalties. R07B proposes separate objective variants: linear full-network spike charge, global quadratic instead of current per-neuron squared mean, per-example quadratic or per-neuron soft cap if justified. No objective change implemented; new variants require explicit versions and unit tests. Use validation-only Pareto and preregister acceptable accuracy/spike constraints before confirmation; keep selected/final and actual checkpoint weights consistent. Existing scalar-L1 runner, LR/L2-only analyzer and save_artifacts_for=none require a joint-grid/cross-group analysis and checkpoint retention design before launch. Documented full plan in [accuracy and spike efficiency research plan](rsnn_efficiency_research_plan.md), linked from README, metrics, research guide and gradient docs. No new code, objective, selection policy or GPU run. Proposed factors/budget/accuracy tolerance not yet approved. Previous R08 documentation head 7d7e73798ac8244db2dd4fd3b4cdc671229e950b passed [Health Check 48762089533](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/48762089533).


## R07A approved joint coefficient grid — 2026-12-11

User agreed to joint coefficient search first, retaining current loss definitions. R07B alternative objectives (including output regularization and different aggregation orders) remain documented, not implemented. Recovered both disabled readout L1 and legacy unnormalized L2 expressions from pre-PR12 source cb206777c81069aa14e540af39dacf9a9c52f0e1. Output activity is counted in the efficiency metric, not added to training loss in this experiment.

Approved grid: LR .07944159; L1 0/.0015/.015/.15 x L2 0/.003/.01; seeds 42/43/44, split42, G H I J K L, 12 hidden, 8bit, batch128, 30 epochs, interval0 fixed train evaluation, validation samples and weight telemetry enabled, gradient sample interval5. 12 conditions, 36 repetitions, 1080 epochs, 252 first-batch gradient measurements, expected 129600 validation sample observations (if 120/sample epoch). Use GPU1 single slot for initial strict matched comparison; do not infer multiworker gradient overhead from previous concurrency tests. Data hash and clean pinned revision checks before launch. Exploratory coefficient selection only; no accuracy tolerance chosen for final deployment, no altered checkpoint selection or saved weights in this grid. Retain all full-budget histories.

New explicit --reg-spikes-grid option, mutually exclusive with scalar --reg-spikes; legacy plan shape unchanged. Worker uses per-cell L1 overrides; export retains joint planned factor and independently checks actual journal/NPZ coefficient and saved parameters. Aggregate analyzer groups LR/L1/L2 and pairs one-factor changes, derives exact full-window hidden/output/total spikes, reports complete-grid selected/final Pareto frontier and descriptive 0/1/2 pp sensitivity. Companion analyzer reports sample-level total spikes and selected/final class/correctness-stratified means and p50/p90/p95. No new objective, raw gradients or test outcomes added to exports. Added regression tests for joint planning/worker override, duplicate/invalid factors, export identities, actual CPU backend provenance, Pareto and sample totals. Verification pending at the time of this entry. No GPU execution by assistant; operator to run only after CI or local tests pass. Early-stopping consumer must not group joint cells by LR/L2 alone; adapter agreement remains open. See [efficiency research plan](rsnn_efficiency_research_plan.md).

R07A execution pin: `ff4983476b1799848d6b364a040701c598e3a4bb` passed the full CPU suite ([48765316743](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/48765316743)), including joint planning, worker override, export coefficient identity, paired factor comparisons and total-spike/sample analysis. Later changes through 3ceb1028274039885584f1e1a81fad921455b0cd are documentation and an additional real-backend regression test only; no runtime source differences (verified commit comparison). Use the passing revision in a new detached worktree, preserving existing checkouts. Additional backend regression CI and adapter coordination remain open. No workstation execution yet.


## R07A-W weekend campaign — approved 2026-12-11

Initial R07A launched on GPU1 then operator restarted on GPU0:4; current run controlled_rsnn_20261211_114536_744235_1580662, pinned ff4983476b1799848d6b364a040701c598e3a4bb. Preserve interrupted run separately. At 12:54 CET operator monitor 212/1080 epochs, 3.10 epochs/min. Reopened interim research.zip (12:56:29 CET export): all five payload hashes valid, 217 unique epochs, four exact full-budget seed42 repetitions, 97 partial seed43 epochs, 50 gradient samples, no issues, coefficients/cadence verified, same clean revision/A6000/split/dataset stat identity/full-window spike scores. Mean epoch duration 76.384s. Seed42 best/final accuracy and final total spikes for neither, L2=.003 only, L2=.01 only, L1=.0015 only respectively: 53.89/42.50%/4935.14; 86.25/82.50%/481.58; 87.64/87.08%/248.60; 56.81/56.81%/4505.44. Historical L1 alone reduces ratio-of-mean trajectory spike counts by 2.30/3.62% across 30/23 matched epochs in seeds42/43, with mean accuracy gains .147/.200 pp; median input L1/classification gradient ratio 2.242/.045% respectively. Preliminary only, no complete three-seed condition, larger L1 values not observed, sample companion absent; no test outcomes or final ranking. Detailed evidence in [efficiency research plan](rsnn_efficiency_research_plan.md).

User approved ~48h weekend expansion replacing smaller proposed supplementary grid. Six LR levels .01/.03/.05/.07944159/.12/.20 x four L1 0/.0015/.015/.15 x five L2 0/.001/.003/.01/.02 = 120 unique cells. Same objective and fixed settings; no output penalty or alternative loss. GPU0:4 continues existing 1080 epochs, then 8 missing L2 cells x seeds42/43 (480 epochs), then 100 cells at other five LR x seeds42/43 (6000 epochs). GPU1:3 runs all 120 cells x seed44 (3600 epochs), only if available, or waits for any existing supplementary scheduler. Primary 360 repetitions/10800 epochs; 12 existing GPU0 seed44 repetitions are separate hardware bridges, total 372/11160 epochs, 2604 gradient measurements and expected 1339200 validation samples. Seed/GPU main effects confounded, within-seed factor contrasts hardware-matched; never treat bridge seed44 as independent fourth seed or substitute for missing primary rows. GPU0 remaining 7348 epochs as of 12:54, projected 39.5h at 3.10/min, 47.1h at 2.6/min; GPU1 hypothetical 24–30h at 2–2.5/min. 48h target not hard deadline or guarantee; simultaneous gradient concurrency unbenchmarked, shared Isaac Sim performance unquantified.

Provided local operator wrapper /tmp/rsnn_weekend_20261211/run_lane.sh in chat, isolated worktrees, GPU0 waits for current scheduler SUCCEEDED, per-stage plan/dataset hash/pin checks, GPU samples and separate validated exports; stop failed lane and preserve partial evidence. Wrapper execution/launch of continuations not confirmed. No new runtime source committed; executing checkout untouched. Next acceptance gate: verify four stage aggregate archives and linked companions, map by explicit LR/L1/L2+seed+GPU role while preserving canonical IDs, reconcile overlapping snapshots, verify full primary coverage and report missing/failed cells without substituting bridges; global selected/final Pareto, 3-factor interactions, class/sample efficiency and gradient diagnostics, bridge differences separately. Cross-archive analyzer not implemented yet; no final deployment tolerance/checkpoint policy selected. R07B/R09 remain deferred.

CI: additional real-backend regression head 53c14ecc57d40f1e14dc656500dcfd06622f93e4 passed [48765486841](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/48765486841); previous documentation head 835422c052882e4e21aefec6dffc26ba8c6a499f passed [48765709809](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/48765709809). Keep execution pin unchanged. Adapter agreement remains open.


## R07A-W completion and local analysis handoff — 2026-12-15

Operator supplied rsnn_weekend_inventory.json. Scheduler manifests report
all four expected stages SUCCEEDED, 12/8/100/120 conditions, 36/16/200/120
repetitions, 1080/480/6000/3600 epochs. Initial canceled GPU1 single-worker
run excluded. Successful initial GPU0 run started 2026-12-11 11:45:36 CET;
last GPU0 stage ended 2026-12-13 05:42:46 CET (~41h57m elapsed).
Stage scheduler wall times 21699.028/9772.989/119501.353/96848.437s;
rates 2.986/2.947/3.012/2.230 epochs/min. All four report folders contain
research.zip and linked validation_samples.zip by inventory, with declared
observations 129600/57600/720000/432000; recorded dataset hashes match.
Inventory contains manifest declarations, not the payload bytes: no claim
of independent archive integrity or scientific results yet.

Operator identified zero-based/one-based data confusion and is fixing it
on another branch. Keep current analysis strictly under recorded semantics;
no silent index shift, no change to training sources or prior archives.
Treat rankings, sample labels and any conclusions as exploratory until
the impact on actual data/targets/evaluation is understood.

New local consumer scripts/analyze_rsnn_campaign.py and
scripts/plot_rsnn_campaign.py, regression tests and
[local analysis workflow](rsnn_weekend_analysis.md) committed on this branch.
Strict explicit four-stage mapping from inventory, exact aggregate and
companion validation via existing consumers, factor/seed/GPU role keys,
primary and bridge separation, paired contrasts and interactions, global
selected/final Pareto, tables/plots and sample diagnostics. Reject ambiguous
or incomplete campaign inputs; arbitrary snapshot reconciliation remains
open. Operator to execute in separate analysis worktree and return compact
derived report; full real-data validation and index semantics verification
pending. No new GPU runs or objective changes. Prior weekend plan CI
[48779698931](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/48779698931)
passed. New analyzer CI pending at time of writing.

### Local campaign integration correction — 2026-12-15

Operator ran four new helper tests on Python 3.12: 4 passed. First actual stage passed the existing controlled archive analyzer, but campaign execution stopped at its return-value unpacking (five returned values, four expected). Fixed caller to discard the individual-stage contrasts explicitly, preserving the curve output. Added aggregate-only integration regression using actual synthetic schema-v1 ZIPs for all four stages, 11,160 epochs and 372 repetitions, rather than only testing helpers. Fix and test committed at 1fe5d021f8a605bd8168fd5f1227d2ca06df6a64; CI and real rerun pending. No source archive or training change, and no indexing correction. Full companion/plot execution still requires real-workstation verification.


### R07A-W local analysis complete and persistent storage — 2026-12-15

Operator reran at 6b9feba771d6661295bedc3910f183b2699ee0db: 5/5 local tests passed, all four strict aggregate and companion validations succeeded, 360 primary +12 bridge repetitions, 11160 epochs, 2604 gradients and 1339200 validation observations. Static PNG/PDF generated; optional Plotly absent. CI [49489290294](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/49489290294) passed. Received derived rsnn_campaign_analysis_20261215_083713.zip; CRC and derived tables checked, original archives not independently rehashed here. Recomputed factorial means, paired contrasts, Pareto, gradient ratios and bridge comparisons; [exploratory findings](rsnn_weekend_findings.md). Best selected cell030 LR=.03 L1=.0015 L2=.02: 84.77%/219.25 spikes, final81.48%/194.17. Best final cell034 .03/.015/.01:82.37%/274.23. All selected Pareto points L2=.02; marginal final L2=.02 vs0 +9.77pp/-1982.16 spikes (72/72 reduce activity); L1=.0015 vs0 +2.12pp/-12.73 spikes, seed-dependent. All 624 bridge metric differences zero; 360 paired epoch non-gradient learning metrics equal, tiny gradient scalar roundoff differences. No definitive ranking before indexing impact understood; one split, no deployable weights. R07B/R09 deferred.

Operator confirmed persistent copy to results/research/rsnn_weekend_20261211 under main repository, ~555 MiB, SHA256SUMS verification silent success, Git ignores results and clean status. Preserve original inventory and source files. Added --campaign-dir relocatable replay, explicit stage folder mapping, unchanged manifest checks and source write guards, synthetic full relocated campaign regression. See [local workflow](rsnn_weekend_analysis.md). Future research should keep durable ignored campaign folders and an independent backup; no training default changed. New relocation CI and real replay not yet verified. No retraining or indexing fix here.


### R07A-W reproducible scientific report — 2026-12-15

User requested that all computed results and scientific assessments be
available locally as a durable Markdown report, not only conversation or
handwritten findings. Added scripts/report_rsnn_campaign.py: read validated
persistent analysis tables, independently recompute primary condition means,
selected/final Pareto, balanced factor marginals, matched differences and
conditional L1 by seed, paired interactions, reference and candidate
diagnostics (learning curves, gradient ratios/alignment, losses, weight
movement, class/sample tails and persistence), and bridge comparisons.
Report writes report.md with relative PNG links and matching PDFs, optional
HTML, machine-readable tables, source SHA-256/revision metadata and output
SHA256SUMS in a new persistent sibling folder. Original results untouched;
no new training or test data. Report candidate rule is descriptive (highest
selected mean accuracy, fewer spikes on ties); recorded indexing caveat
remains explicit. Added full synthetic report regression exercising real
derived CSVs, sample checks, static figures and checksums, and documented
invocation in [local analysis workflow](rsnn_weekend_analysis.md).
Relocation CI [49490860788](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/49490860788)
passed; real relocated replay not yet verified. New report CI and actual
local report execution pending. The dated weekend findings note is
retained for provenance, not treated as the report's numeric input.


### R07A-W scientific report verification — 2026-12-15 09:42 CET

Operator supplied scientific_report_20261215_094123.zip generated with
8384f3a7266e9c9e5845edd8b92fbf12b7f114d2. Report ZIP SHA-256
27cf4b665a77dea1e8abdc90e3b380162bc1fc3fcfa6c0ebaf1a12f7b55492ce.
Verified ZIP CRC, all 60 output manifest checksums, no duplicate or unlisted
files, 19 CSVs, 19 PNGs, 19 PDFs, all Markdown relative links resolve.
13 source table/summary hashes match the previously received derived
campaign ZIP exactly. Independently recomputed all 120 condition means
(max absolute discrepancy 9.095e-13), all 15 marginal-level rows and 62
matched factor-effect rows (counts, accuracy/spike differences and
improvement counts), both Pareto frontiers, candidate 21-batch median
gradient ratios, pooled selected/final sample counts/accuracy/mean/p95
and 360 paired bridge epoch learning curves. All checked results agree.
624 phase bridge differences are zero. Local report confirms cell030
selected 84.77%/219.25 spikes and final81.48%/194.17, cell034 final leader
82.37%/274.23; selected/final candidate p95 338/275.1 spikes. Report
contains full assessment and explicit indexing limitation. Original
training archive payloads not independently revalidated here. Optional
Plotly HTML absent; static report complete. Report CI
[49492262384](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/49492262384)
passed. Scientific report generation/verification milestone complete;
preserved-path full campaign replay and indexing impact still open.
No new training, objective or deployment selection authorized.


### R07A-W supplementary analysis — 2026-12-15

User approved A01–A04 on the existing campaign, with A05 semantic sample difficulty deferred to the indexing audit and A06 formal stopping-policy replay coordinated separately. Added [supplementary analysis and findings](rsnn_weekend_extended_findings.md), CPU-only generator, helper regression tests and source/output checksums. Original report and training code unchanged. Four helper tests passed locally in the analysis environment; executed on original and replay derived tables (15 supplementary CSVs identical, 4 PNG/PDF pairs). All 12 replay CSVs and summary JSON byte-identical to original; local preserved-path invocation and original archive payloads not independently verified. Cell035 LR=.03 L1=.015 L2=.02: final81.34%/203.66 spikes, worst seed78.61%, worst recorded class-seed51.67% (highest grid), p95 278.05 spikes, peak drop .23 pp. Cell030 final81.48%/194.17, worst seed74.44%, worst class-seed22.50%, p95 275.10, peak drop3.29 pp. 131/360 repetitions lose >=5 pp, 77 select epoch30. Late input L2 projection -.163 vs -.079 and input effective turnover .267 vs .281 for cell035 vs030. No causal mechanism or definitive configuration selection established. One split, three seeds, recorded indexing unresolved. Repository CI and operator-local supplement execution pending.


### R07A-W offline stopping/pruning replay (A06) — 2026-12-15

User approved retrospective analysis and explicitly requested local workstation execution with only compact derived report/evidence shared. Added [A06 local workflow and protocol](rsnn_weekend_stopping_replay.md), operator-local CPU script and synthetic helper tests. Reuse exact pure engine from feature/rsnn-early-stopping at c4b82cd83d6e68657a49bf0ee80b9b48b563fcc0 with blob verification; existing 19 expected-accuracy policies plus descriptive first-best oracle; separate three illustrative synchronous pruning schedules. Validate primary coverage, provenance and checkpoint semantics, exclude bridges. Report epoch savings, regret tails and false stops, activity/macro/NLL/margin deltas, all-seed rankings, tie-aware top-ten recovery, subgroup and pruning survival. Derived curves lack epoch timing and per-class vectors; do not infer worker time or class safety. No raw-data transfer, no training or live policy, no ES branch modifications. Prior supplement Health Check passed. New tests, repository CI, operator-local replay and evidence review pending. Indexing and adapter handover remain open.


### A06 replay evidence and focused follow-up — 2026-12-15

Operator supplied stopping_replay_20261215_121850.zip. Verified CRC, 11/11 checksums, 19 policies x360 primary rows and 19x120 condition rows; independently reproduced all 19 saved epoch, mean/p95 regret, >5 pp counts and Spearman statistics with round-trip float parsing; checked pruning savings and top-ten survival. Actual prefix decisions and original archive payloads not independently rerun here. Health Check 49527481375 passed on 59c86cd. No repetition policy meets combined screening targets; oracle1683/10800 (15.58%) zero-regret. Margin10/10 saves268 epochs, 11/39 false stops, 5 >5 pp; cell042 seed44 regret12.22pp and +215.96 spikes. Aggressive accuracy pruning saves4500 epochs (41.67%), retains all top-ten and prior shortlist, but all schedules lose one of five selected accuracy/spikes Pareto cells (cell115); aggressive also loses cell070 from worst-seed frontier. No active stopping/pruning approved. Added [A06 follow-up](rsnn_weekend_stopping_followup.md) for local revalidation of aggregate archives/replay, recorded class regret, measured epoch-core worker time and prefix-frontier protected pruning. New tests/CI and operator execution pending. Tracker review: R02/R03 adapter/provenance work separate, R05 causal timing repeats require approval, R06 agreement/indexing pending, R07 preserved-path invocation/indexing open, R09 schedule work deferred, R10 ongoing. Focus on A06 first; no additional training or raw transfer.


### A06 local follow-up verified — 2026-12-15 12:25 CET

Operator 2/2 tests passed at 478fc7d; Health Check [49528513915](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/49528513915) passed. Derived stopping_followup_20261215_122512.zip CRC/8 checksums, 41,040 class comparisons, 114 class summaries, 19 worst-class summaries, 6840 full/retained class means vs prior replay (max discrepancy 2.22e-16), six survivor/epoch-savings counts and timing fractions independently verified. Source and replay hashes match prior evidence; local aggregate revalidation and pinned causal decision reproduction reported, raw archive bytes not independently checked here. Measured coverage 10800/10800, 232.75 summed worker-hours. Margin10/10 saves 2.44% measured time; 10/39 actual stops lose >5 pp on at least one recorded class, max75.83 pp. Cell055 seed44 has zero micro regret but recorded J loses35 pp and retained spikes increase137.475. Moderate protected pruning saves1800 epochs/16.48% measured time, all selected mean (5/5) and worst-seed (7/7) frontier points, final mean5/7 and worst-seed8/9; aggressive saves4500 epochs/41.44% measured time but retains only selected4/5,5/7 and final4/7,6/9. All retain top10 selected accuracy. See [verified follow-up and handover](rsnn_weekend_stopping_followup.md). A06 exploratory analysis complete; keep repetition-level stopping disabled, no active pruning, moderate protected candidate for independent full-budget shadow replay only after indexing impact assessed. No more parameter tuning on same campaign recommended. R02/R03 adapter/provenance work separate, R06 consumer agreement, R07 indexing/preserved-path companion replay and R09 future objectives/schedules still open. No new training or raw-data transfer.


### Input-channel clarification and grouped forward queue — 2026-12-15

Operator confirmed class indexing and identity correct; 0/1-based defect is in input channels, at least one complete channel discarded. Prior class/confusion/regret results are valid for the observed historical incomplete input representation; no target remapping. Exact affected revisions/channel mapping and corrected-input transfer still open. Earlier ambiguous caveats superseded by this clarification; preserve old results. User approved three groups: [existing evidence (E), input correction (I), new experiments (N)](rsnn_research_work_groups.md). A05 historical sample difficulty unblocked subject to split identity checks. A06 exploratory complete; prior documentation Health Check 49529493115 passed. E01/R02 current priority: added [pinned consumer acceptance audit](rsnn_consumer_audit.md), operator-local script and synthetic helper tests. Compare all four archive scopes, exact fields/provenance, 19 policy results and duplicate idempotence/mixed-scope rejection. No raw-data transfer, no ES branch change. Tests, CI and actual consumer acceptance pending. Real partial/final overlapping snapshots and historical NNI remain E02; companion agreement E04. No new training or runtime policy.


### E01 verified; E02 prepared — 2026-12-15 13:29 CET

Operator 2/2 tests passed at 9ed11ac; Health Check 49530412848 passed. consumer_audit_20261215_132958.zip CRC/2 checksums and source summary/four archive hash matches verified; 11160 epochs, 372 eligible repetitions, 7068 policy outcomes, 394856 reported checks, zero mismatches/issues. Duplicate archive identical results, mixed scope rejected. Local raw archive validation and actual consumer invocation not independently rerun in chat. E01 closed for four controlled scopes, R02 remains open for genuine overlap/historical/grouped compatibility and companion agreement. See [verified evidence](rsnn_consumer_audit.md). Added [E02 local overlap audit](rsnn_snapshot_overlap_audit.md) and two synthetic tests; requires at least two genuine distinct same-scope v1 snapshots, refuses duplicate-like evidence. Checks union, exact-source priority, conflict quarantine, missingness and eligibility; historical NNI API exports separate. New tests/CI and operator execution pending. If genuine snapshots unavailable, mark blocked and continue E03. No training or raw transfer.


## E02 verified genuine controlled overlap — 2026-12-15 13:38 CET

Operator 2/2 tests passed at dee95f0; Health Check [49540935896](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/49540935896) passed. Received snapshot_audit_20261215_133806.zip (SHA-256 a053572086b518b34337c41b3be44257afab429e2aa9d2900f3215a40371870a); CRC, both output checksums and count sums verified. Four genuine snapshots of controlled_rsnn_20261210_112212_827979_545064: 635/708/810/810 observed epochs, 20/21/27/27 exact full budgets. Reconcile 2963 epoch occurrences to 810 unique epochs and all 27 eligible repetitions. All 810 overlap; 6138 missing-to-available and 297 rounded-to-exact field reconciliations, 141724 reported checks, zero mismatches, conflicts, producer rejections or consumer issues; reversed argument order invariant. Older schema-v3 epoch repository_commit/split_fingerprint/dataset_identifier absent even in final exports; do not infer missing values. Verified derived evidence only; underlying archives and merge decisions executed locally, not independently rerun in chat. Genuine controlled snapshot subtask complete, historical NNI/grouped provenance remains open. E03 next.

E03 implemented: [sample difficulty protocol](rsnn_sample_difficulty.md), local generator and three helper tests. Validate sample identities, fractional credit, spike/margin and class/phase consistency, persistence bounds; aggregate class/sample rank profiles, confusion, seed stability, factor sensitivity and candidate differences. No raw sample IDs/scores transferred. Local tests, actual execution and CI pending; no new training. Historical input-channel limitation preserved.


## E03 verified results — 2026-12-15 13:44 CET

Received sample_difficulty_20261215_134422.zip (SHA-256
9545919fc25a0480b051f394c17313ae08d0983508a88acc94aced0f94477fca).
ZIP CRC, 10/10 listed hashes, all six source hashes against the original
derived campaign ZIP verified. Eight CSVs: 120 rank-only profiles, six
class summaries, 72 confusion cells, 42 seed-rank rows, 720 within-cell
seed-pair rows, 180 factor-level class rows, 36 factor-sensitivity rows,
60 candidate-class rows. Reproduced class means/median/min/max, persistence,
threshold counts and within-class selected/final rank correlations from
rank-only profiles; all confusion rows sum to one (max residual 3.33e-16).
Local analysis generated successfully; targeted local pytest terminal output
not supplied, repository [Health Check 49542314131](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/49542314131)
passed. Original sample payload validation upstream; no independent raw
sample analysis in chat.

| Class | Selected mean credit % | Final mean credit % | Mean epoch credit % | Final samples <=50% |
|---|---:|---:|---:|---:|
| G | 67.64 | 59.62 | 42.72 | 2/20 |
| H | 62.99 | 53.03 | 42.75 | 5/20 |
| I | 52.45 | 52.10 | 36.39 | 8/20 |
| J | 44.54 | 41.84 | 29.13 | 15/20 |
| K | 99.28 | 98.60 | 85.40 | 0/20 |
| L | 90.64 | 83.09 | 63.61 | 0/20 |

Across grid all-sample mean selected 69.59%, final 64.71%. Final 30/120
samples <=50%, two <=25% (hardest H 13.91%, I 19.95%); selected 23/120
<=50%. Every sample reaches >=66.67% mean final credit over three seeds in
at least one of the 120 cells; not intrinsically unlearnable or necessarily
learnable by one common configuration. Hardest H has <=50% in 119/120 cells,
hardest I in 112/120. J zero-credit fraction over epochs 61.48%, never-credit
repetition fraction 12.40%; K final near ceiling. Final expected confusion
H->I 25.6%, J->G 24.1%, G->J 18.9%, I->H 16.7%; no causal missing-channel
attribution. Pooled seed sample-ranking Spearman final .8825/.8293/.8641,
but within-cell seed-pair median .2612 (selected .2829). Pooled rank partly
reflects between-class difficulty; within-class final correlation ranges I
.616-.807, J .415-.689, H .089-.585; K ceiling/ties. Candidate cell035 final
vs cell030 improves H +5.00 pp and J +5.56, reduces I -7.22 and L -3.33;
cell055 J +10.83 but L -17.50. Final mean sample range across LR marginal
levels larger than L2 and L1 for all six classes; compare sampled ranges,
not standardized factor importance. Same 120 samples repeated, one split,
three seeds, seed/device confounded, grid weighting. No new training,
test-set use, or corrected-input claims. E03 complete within scope.

E04/E05 next: [local companion/reproducibility audit](rsnn_companion_reproducibility.md) implemented with three synthetic tests. Verify preservation hashes, full companion replay on persistent path, 13 numerical files, four companion-as-aggregate and one mismatched-pair rejection, regenerate and verify local A01–A04 report. Only compact audit shared. Local tests, actual execution and CI pending; E04 explicit consumer agreement remains open. E07 [handover proposal](rsnn_early_stopping_research_handover.md) prepared for ES review; no ES branch change. E02 historical/grouped NNI provenance remains open. No training or raw transfer.


## E04/E05 verified operator-local results — 2026-12-15 13:49 CET

Received `companion_repro_audit_20261215_134911.zip`, SHA-256
`8971f3051014e53df0f8b05aa7953965d7cade32e9d20312d497d81f662c988c`.
ZIP CRC and both listed SHA-256 checksums verified, no unlisted payloads.
Independently checked every one of the 13 original/replay numerical hashes
against the previously shared campaign ZIP, all eight aggregate/companion
hashes against its summary, all eight extended-report source hashes against
the numerical replay, and stage count totals. The operator-local audit
reports all scoped checks passed. [Health Check 49543487950](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/49543487950)
passed at `4d470deb18650ed924786d5985bc32a63499a532`. Targeted local pytest
output not supplied.

- Original preservation manifest: 2,601 entries verified locally.
- Four strict linked aggregate/companion replays: 372 repetitions, 11,160
  epochs, 1,339,200 validation sample observations (includes 12 bridges).
- Four companion-as-aggregate rejections and one wrong-pair rejection passed.
- Preserved-path full numerical replay: all 12 CSVs and summary.json
  byte-identical to original. Full replay kept locally.
- A01–A04 report: 25 output hashes verified locally, 15 CSVs, four PNG/PDF
  pairs, 19 valid relative links. Report and manifest hashes recorded in
  audit.json. Full report kept locally; no PDF byte-equality claim.

The original archive bytes and full regenerated report were not independently
revalidated in chat; verification here concerns the compact evidence and
its consistency with previous derived artifacts. E05 complete; E04 technical
boundary checks verified. Explicit ES consumer-contract review and E07
handover acceptance remain pending, not automatically closed by these
negative tests. No sample-aware ES support, live stopping or new training.

E06 prepared: [measured campaign cost analysis](rsnn_campaign_cost.md), CPU-only, grouped timing and archive storage evidence, no per-epoch transfer. Gradient timer nested in optimization, no causal overhead or makespan inference. Local tests, CI and execution pending. E02 historical/grouped provenance, E04/E07 explicit review remain open; N04 repeated benchmarks require approval.


## E06 verified local results — 2026-12-15 13:53 CET

Received `campaign_cost_20261215_135317.zip` SHA-256
`38f0678140999746d0c7f0539bbd7e8443dc52caa655a6ce6413f6acd6dcd81a`.
CRC and all seven output checksums verified, all eight source archive
hashes and source summary SHA-256 match original derived campaign evidence.
Independently reproduced the 2,520 primary and 84 bridge gradient timing
counts, sums and means from the earlier gradient table (primary p95 also
matches); 10,800 primary epoch-core time agrees with A06 full baseline.
Reconciled counts and duration sums across stage, sampling and window
tables (max absolute rounding residual 3.64e-12). Health Check
[49544330517](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/49544330517)
passed on b22749b. Targeted workstation pytest output not supplied.
Original timing archive validation performed locally, not repeated in chat.

| Primary measured quantity | Result |
|---|---:|
| Epoch-core sum | 837911.7916 s (232.753 h) |
| Mean / median / p95 epoch | 77.584 / 76.851 / 87.869 s |
| Optimization sum (includes gradient timer) | 702592.3213 s (195.164 h), 83.850% |
| Validation sum | 135017.2618 s (37.505 h), 16.114% |
| Fixed train evaluation sum | 0 s |
| Gradient measurement sum | 21092.1178 s (5.859 h), 2.517% of epoch core |
| Gradient share of optimization | 3.002% |
| Mean / p95 sampled gradient timer | 8.370 / 12.250 s |
| Mean sampled / unsampled epoch | 83.428 / 75.806 s |

All phase timing fields have 10,800/10,800 primary coverage. Bridges:
360 epochs, 27688.5782 s (7.691 h) epoch core and 652.5214 s gradient
timer. Stage throughput 2.230–3.013 epochs/min (different stages/devices,
concurrency/workload; not an isolated comparison). Four aggregate ZIPs
11,374,888 bytes (10.848 MiB); four companion ZIPs 24,634,345 bytes
(23.493 MiB), about 2.17x aggregate storage. Do not equate archive size to
marginal telemetry runtime/storage of all raw artifacts.

Sparse first-batch diagnostics at the existing seven-epoch cadence have
modest measured timer share in this campaign. Retain as a proposal for
future diagnostic runs, not a change to defaults or causal speedup
estimate. No separate sample/weight timer, allocator peak, energy or
parallel makespan conclusion. E06 complete within descriptive scope;
precise overhead/concurrency experiments remain N04 approval-gated.

Next E02/R03: [historical grouped HPO scope audit](rsnn_hpo_scope_audit.md) implemented with two helper tests. Operator-local completed group required, temporary exports only; compare group/direct trial aliases, exact metrics, source/provenance coverage, eligibility and mixed-scope rejection. Real execution, tests and CI pending; NNI manager/SQLite status and scope design not claimed solved. E04/E07 explicit consumer review pending. No new training.


## Verified historical HPO audit — 2026-12-15 13:57 CET

Operator reports 2/2 targeted regression tests passed at 683f5cd.
Received `hpo_scope_audit_20261215_135749.zip`, SHA-256
`86b2df838800d7cbfc6ae03fdf424a7c5b694ce4705843c89859fa28d2616867`.
ZIP CRC and both listed checksums verified, no unlisted payloads.
Local exporter and pinned reader execution reported, not independently
re-executed against original result folders here.

| Scope | Conditions | Epochs | Repetitions | Eligible | Producer issues | Consumer issues |
|---|---:|---:|---:|---:|---:|---:|
| Grouped | 88 | 7556 | 256 | 248 | 0 | 8 |
| Direct trial | 1 | 90 | 3 | 3 | 0 | 0 |

Grouped validation sources: 7440 NPZ, 116 rounded log; timing 7300
log_interval and 256 unavailable, no measured_epoch values. 80 conditions
FINAL_SUMMARY_PRESENT, eight UNKNOWN; not authoritative NNI manager status.
All observed epoch/repetition seeds known. All ten audited epoch provenance
fields absent in both scopes. Eight repetitions ineligible; the compact
report does not specify their individual exclusion reasons. Eligibility here
means reader exact-full-budget, not verified compatibility with all ES
policy semantics or a complete HPO ranking.

All 90 shared physical epochs have different canonical scope IDs as expected;
270 shared exact fields agree, no exact conflicts or unmatched epochs.
Mixed scopes rejected. The scoped alias check passed. However grouped
export contains 87 log-derived timing estimates for that trial and direct
export contains none. Source inspection identifies a concrete bug:
discover_non_grid builds logs from the export root, rather than the
physical nested trial path.

## R03 targeted log lookup correction

For the supported original repository layout, map
results/<ordinary> to logs/<ordinary> and results/<group>/<trial> to
logs/<group>/<trial>, independent of export scope. Retain the prior lookup
for nonstandard layouts; do not recursively search for ambiguous trial
names. Keep canonical scope IDs, exact-field priority, schema and
source files unchanged. Add regression tests for group/direct timing
agreement and ordinary/custom layout lookup. No historical timing is
invented or relabeled measured. Re-export the same completed group using
the existing audit command after tests pass; expect 87 direct log_interval
timings, three unavailable, and zero timing-source differences for this
trial, with unchanged exact values and scope rejection. These are expected
results, not yet verified.

R03 remaining: NNI manager/SQLite status ingestion, structured issue
reporting, stable cross-scope identity design and corrected-input
content-addressed provenance. Defer broader changes pending design review;
do not infer historical metadata or merge aliases. E04/E07 explicit consumer
review remains open. No new training or runtime policy.

See [historical HPO scope audit and R03 correction](rsnn_hpo_scope_audit.md). Implementation verification pending; original historical reports untouched.


## Corrected historical scope audit — 2026-12-15 14:00 CET

Received `hpo_scope_audit_corrected_20261215_140002.zip`, SHA-256
`c133cc0716b086739856ab8d16b67b2179e6c47ffda78df0d916d28d804c2c95`.
ZIP CRC and both listed checksums verified, with exactly the three
expected archive members. Pinned reader revision and blob match the
protocol. The operator-local audit reports all scoped checks passed.
The original HPO result folders and temporary exports were not independently
re-executed in chat.

| Metric | Original audit | Corrected audit |
|---|---:|---:|
| Grouped epochs / repetitions | 7556 / 256 | 7556 / 256 |
| Grouped eligible repetitions | 248 | 248 |
| Direct epochs / eligible repetitions | 90 / 3 | 90 / 3 |
| Direct log_interval coverage | 0 | 87 |
| Direct unavailable timing | 90 | 3 |
| Shared physical epochs | 90 | 90 |
| Shared exact field comparisons | 270 | 270 |
| Exact conflicts | 0 | 0 |
| Timing-source differences | 87 | 0 |
| Mixed-scope rejection | passed | passed |

Corrected audit reports no metric-source differences of any kind, no
exact fields available in only one scope, no group-only or direct-only
epochs. All 90 shared physical epoch aliases retain distinct canonical
IDs. Grouped timing remains 7300 log intervals and 256 unavailable.
Recovered direct timing is log_interval, not measured_epoch.
Grouped validation coverage remains 7440 NPZ and 116 rounded-log
observations; direct validation remains 90 NPZ. Eight grouped consumer
issues and zero producer issues remain, with 248/256 eligible repetitions.
All ten audited historical epoch provenance fields remain unavailable.
No inference of NNI manager status or individual exclusion reasons.
The compact report verifies coverage, source labels and exact-field
agreement, not equality of each rounded timing value.

Reported exporter script SHA-256:
`c14078e4b942a34ea83269e3fed2da820a7e7e13cb337e894a4a7149d8d7aa3f`.
Targeted real-data correction verified; post-correction local pytest
terminal output not supplied. Earlier two audit helper tests passed.
No more historical groups required for this scoped acceptance.
E02 complete for tested controlled overlaps and the selected historical
group/direct alias scope. Broader R03 structured issues, NNI manager
ingestion, stable scope identity and corrected-input provenance remain
open design items; do not mark parent R03 complete. E04/E07 explicit
consumer review remains pending. No new training or runtime policy.

See [historical HPO verification](rsnn_hpo_scope_audit.md). Existing-campaign evidence collection complete for planned scoped analyses; E04/E07 review, broader R03 design and Group I evidence remain open. No further local analysis command required at this point.


## Permanent local handover evidence

See [local evidence registry](rsnn_early_stopping_evidence_registry.md). Operator verified the initial 10-file preservation manifest (nine pilot ZIPs and one consistent SQLite backup of tvm4lyk7; ~20 MiB). Remaining three NNI DBs, benchmark/smoke/plan artifacts and local-versus-remote ES worktree relationship are pending preservation/inspection. Original weekend campaign remains in its verified persistent directory. Historical snapshot files not found by the initial glob are not claimed preserved. No raw payloads in Git; no cleanup or merge in this task.


## Final evidence preservation verification

Operator verified the expanded 132-entry checksum manifest (~38 MiB) at `results/research/early_stopping_handover_20261215/`, all four SQLite backups, seven temporary research directories and historical helper/metadata copies; initial manifest retained, no symbolic links, clean primary worktree. The [evidence registry](rsnn_early_stopping_evidence_registry.md) contains the verified four NNI ID/group mappings and replay access instructions. Local ES checkout is clean, two commits behind remote with zero local-only commits. Preservation complete within identified scope; no raw payload committed, no cleanup or merge performed. E04/E07 consumer review remains pending. Earlier missing historical ZIP bytes not recovered; original result/log directories and backed-up databases available. Independent external backup not verified.
