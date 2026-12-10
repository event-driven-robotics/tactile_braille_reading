# RSNN research follow-up — progress tracker

**Baseline:** PR #12 merged into main at `608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7` on 2026-12-10. Exact PR head `0ed36edd25cb7c8438eac35affe22256fe6c5d43` passed [Health Check 111](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/48554571976).

Previous implementation and scientific evidence: [diagnostics plan](rsnn_metric_diagnostics_plan.md). Exchange contract: [research export schema](research_export_schema.md). Early-stopping design, replay and implementation remain on `feature/rsnn-early-stopping`; coordinate changes, do not implement a stopping policy here.

## Scope and guardrails

- Preserve objective, optimizer, quantizer, validation-only checkpoint selection, HPO training-evaluation interval 0, research interval 5.
- Keep the currently running six-class grid on its original revision; do not modify its checkout or launch competing GPU jobs. Use isolated analysis tooling/worktree.
- Full-budget learning curves and reproducible matched-seed comparisons precede new hyperparameter recommendations. No test metrics in research/HPO selection exports or analyses.
- No additional expensive instrumentation enabled by default. Obtain approval for new GPU runs and gradient passes.
- Track work by explicit status: planned, proposed (decision needed), implemented (verification pending), verified, or blocked. Record evidence and commit/CI for completion; a passed synthetic CPU suite is not a GPU benchmark.

## Tracker

| ID | Priority | Status | Work item / acceptance criteria |
|---|---|---|---|
| R01 | P0 | In progress | Complete six-class pilot analysis using final standardized ZIP; verify checksums, identities, 27 full histories, coverage, objective and loss decomposition; report matched-seed/LR/L2 contrasts, uncertainty, selected vs final metrics, per-class margins, activity, late learning and GPU confounding. |
| R02 | P0 | In progress | Coordinate export adapter with early-stopping agent; agree schema v1 and source/completeness rules, validate real historical and live archives; reconcile overlapping snapshots by epoch ID and report exact conflicts. |
| R03 | P0 | Planned | Harden research export provenance/status and compatibility gaps: historical NNI manager/SQLite metadata where practical, stable scope across trial/group exports, content-addressed dataset identity if cost permits, robust corrupt/partial records, missing fields; explicit allowlists and no source-directory writes. |
| R04 | P1 | Planned | Benchmark train-evaluation intervals 0/1/5 on matched settings; confirm no changed seeded optimization/selection and report measured time/overhead by phase; use identical GPU and concurrency. |
| R05 | P1 | Planned | Benchmark scheduler concurrency and optional weight telemetry overhead using matched workload; measure aggregate epochs/min, worker time, makespan, temperature, memory, CPU/load and actual telemetry costs. No benchmark before active grid finishes and user approval. |
| R06 | P1 | Proposed | Opt-in per-sample validation diagnostics: agree split-index identity, storage and format with early-stopping agent; use existing detached sample statistics, no extra forward passes, no raw/test data. Storage estimate and acceptance tests in export contract. |
| R07 | P1 | Proposed | Investigate smaller normalized L2 coefficients (e.g. 0.0001, 0.0003) and class J / difficult-example separation using final pilot evidence; design controlled matched hardware/seeds before GPU launch. |
| R08 | P2 | Proposed | Sampled BPTT gradient-component diagnostics: quantify autograd cost and memory, define per-matrix classification/L1/L2 norms and alignment, preserve actual update; obtain approval before implementation; do not assume analogous e-prop decomposition. |
| R09 | P2 | Proposed | Investigate regularization schedules only after full pilot/gradient evidence and an agreed scientific question. |
| R10 | P0 | Ongoing | Regression/CI and documentation; verify final head for each implementation, record decisions, limitations, and handovers. |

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
