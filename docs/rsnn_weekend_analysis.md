# R07A-W local campaign analysis

Status 2026-12-15: operator inventory confirms four successful stages and
all four pairs of aggregate/sample exports; actual archives must be validated
locally. Canceled GPU1 single-worker run excluded. Training revision unchanged.
Known zero-/one-based indexing issue being handled separately; no remapping in
this analysis. Results are exploratory under recorded semantics, not evidence
that the target or sample indexing is semantically correct. If the fix changes
training/evaluation semantics, reassess conclusions or rerun as appropriate.

## Run locally (original temporary layout)

Use an isolated analysis worktree, not the training worktrees.

```bash
workon pytorch
ROOT="$HOME/code/tactile_braille_reading"
git -C "$ROOT" fetch origin
git -C "$ROOT" worktree add --detach /tmp/rsnn_campaign_analysis_worktree \
    origin/feature/rsnn-research-followup
cd /tmp/rsnn_campaign_analysis_worktree
OUT="/tmp/rsnn_campaign_analysis_$(date +%Y%m%d_%H%M%S)"
python scripts/analyze_rsnn_campaign.py \
    --inventory /tmp/rsnn_weekend_inventory.json --output "$OUT"
(cd "$OUT" && zip -r "$OUT.zip" .)
echo "$OUT.zip"
```

Requires Python 3.11+, NumPy for sample analysis, Matplotlib for PNG/PDF
figures; Plotly optional for offline interactive 3D HTML. If plotting
dependencies are missing, use --no-plots with a fresh output directory.
--aggregate-only defers companion analysis; it does not relax aggregate
validation. Output directory must not exist; preserve failed output for
inspection and retry in a fresh directory. Do not modify source archives
or silently change the inventory to pass checks. Send error text on failure.

The inventory is only a locator and records manifests, not actual payload
verification. The analysis uses four explicit experiment IDs, checks recorded
dataset hashes, archive manifests and hashes, fixed parameters, exact
full-budget histories, coefficients, split, executed revision, GPU,
classification window and gradient cadence. Validates companion hashes,
sample scores/targets against aggregates and cross-stage recorded memberships.
Primary seed42/43 on GPU0 and seed44 on GPU1; GPU0 seed44 on 12 anchor cells
is a separate bridge, not an independent seed. No partial-grid ranking,
no fallback to bridge data, no training or held-out test data. The strict
final campaign consumer intentionally rejects duplicate or ambiguous inputs
rather than merging arbitrary overlapping snapshots.

## Outputs

- summary.json: provenance, coverage, selected/final Pareto frontiers and
  descriptive accuracy tolerance choices (0/1/2 percentage points).
- conditions.csv: 120 primary condition means, sample SD, extrema and
  valid seed counts; cell_id follows ordered LR/L1/L2 product (not a trial ID).
- repetitions.csv, curves.csv, per_class.csv: original stage/trial/seed
  and role, selected/final metrics and learning curves. Accuracy fractions
  are 0–1, not percentages. Selected = last maximum expected validation accuracy.
- paired_contrasts.csv: single-factor contrasts (higher minus lower level)
  and adjacent-level two-factor differences of differences at fixed third
  factor, computed within each seed then summarized; no causal claims
  about seed vs device, no independent-epoch inference.
- hardware_bridges.csv: seed44 GPU1 minus GPU0 selected/final differences.
- gradient_samples.csv, weight_telemetry.csv: recorded first-batch
  gradient norms/cosines/ratios and per-epoch weight telemetry; undefined
  ratios stay missing. Bridge rows marked explicitly.
- sample_selected_final.csv, sample_spike_summary.csv, expected_confusion.csv,
  sample_persistence.csv: recorded labels/indices, selected/final sample
  scores, hidden/output/total spikes, class/correctness-stratified mean
  and p50/p90/p95, fractional expected confusion and per-repetition
  persistence counts. No semantic indexing correction.
- figures/: selected/final heatmaps, Pareto and interaction plots (PNG/PDF),
  offline interactive 3D HTML if Plotly installed. Ordinal factor axes
  preserve zero levels; log10(1+count) for activity heatmap colors.
  Static plot labels and data are exploratory.

No raw validation journals, tactile signals, test outputs, or model weights
in the result package. Original report archives remain on workstation.
One split limits generalization; selected and final metrics refer to the
same epoch within each phase; spikes are not energy. This is not a new
checkpoint selection or accuracy tolerance decision.

The strict stage analyzer and companion reader are reused, not replaced.
Synthetic regression tests check campaign design, primary/bridge separation,
known paired interaction and provenance rejection; real campaign execution
and indexing semantics verification remain outstanding.


## Persistent campaign storage and replay

Operator confirmed copying the complete weekend campaign to
`$HOME/code/tactile_braille_reading/results/research/rsnn_weekend_20261211/`
on 2026-12-15 (~555 MiB), generating SHA256SUMS and successfully checking it,
with a clean Git status and results/* ignored. Keep inventory.json unchanged
as a historical locator. Layout: analysis/, reports/{initial,gpu0_missing_l2,
gpu0_remaining_grid,gpu1_full_grid}/, raw_runs/, logs/, original combined
ZIP, run_lane.sh, inventory.json and SHA256SUMS. Original archive bytes
and canonical experiment identities are retained. The relocated raw runs
and logs are archival copies, not active scheduler directories.

Use a separate analysis checkout of the current analysis branch:

```bash
ROOT="$HOME/code/tactile_braille_reading"
DEST="$ROOT/results/research/rsnn_weekend_20261211"
(cd "$DEST" && sha256sum -c SHA256SUMS --quiet)
OUT="$DEST/analysis_replay_$(date +%Y%m%d_%H%M%S)"
python scripts/analyze_rsnn_campaign.py \
    --inventory "$DEST/inventory.json" --campaign-dir "$DEST" --output "$OUT"
(cd "$OUT" && zip -r "$OUT.zip" .)
```

--campaign-dir selects the preserved reports directory by explicit stage
role; original manifest, archive size, dataset checksum and downstream
payload/identity checks remain unchanged. No /tmp lookup is required for
source data. Output must be a new directory outside the reports/raw_runs/
logs and original source paths; never overwrite existing analysis.
Regression covers all four synthetic stage archives relocated away from
nonexistent original paths. Existing SHA256SUMS covers the initial
preservation snapshot, not newly generated replay artifacts. Save a separate
checksum manifest for each future analysis or additional backup. Preserve
the original manifest rather than replacing it silently.

General workflow: use persistent ignored results/research/<campaign_id>
for reports, raw runs, logs, manifests and derived outputs. Temporary
worktrees may be used for execution but must not be the only copy of
scientific artifacts. Record exact code revision, dataset checksum,
settings and canonical identities. Copy and verify before removing any
temporary data; keep an independent backup on institutional storage if
available. No large experiment outputs or test metrics in Git. This is
a storage convention, not a change to the default training runner.


## Generate the self-contained scientific Markdown report

The local combined analysis is the numerical source of truth; the
[exploratory findings note](rsnn_weekend_findings.md) is a dated human
interpretation, not an automatically regenerated output. To reproduce
the assessment from the persistent analysis tables, use the separate
report generator (no need to rerun the original archive analysis).

From an analysis checkout containing scripts/report_rsnn_campaign.py:

```bash
workon pytorch
ROOT="$HOME/code/tactile_braille_reading"
DEST="$ROOT/results/research/rsnn_weekend_20261211"
(cd "$DEST" && sha256sum -c SHA256SUMS --quiet)
OUT="$DEST/scientific_report_$(date +%Y%m%d_%H%M%S)"
python scripts/report_rsnn_campaign.py \
    --analysis "$DEST/analysis" --output "$OUT"
(cd "$OUT" && sha256sum -c SHA256SUMS --quiet)
(cd "$OUT" && zip -r "$OUT.zip" .)
echo "Markdown report: $OUT/report.md"
echo "Report bundle: $OUT.zip"
```

Open report.md in VS Code Markdown Preview. Keep its tables/ and figures/
directories alongside it, or use the ZIP to move the self-contained bundle.
PNG previews are embedded with relative links; corresponding PDF figures
are saved for reuse. Optional Plotly generates standalone offline HTML.
Dependencies: existing Python 3.11+, pandas, NumPy, Matplotlib; Plotly
optional. No GPU or training dependency needed for report execution.
--aggregate-only explicitly omits sample diagnostics; --no-plots skips
figures (not recommended for the final report). Output must not exist and
must be outside the source analysis directory; use a new versioned folder
for each regeneration. Original SHA256SUMS covers the initial preservation
snapshot; the new report has its own checksum manifest.

The generator recomputes 120 condition summaries and both Pareto frontiers
from the repetition-level table, compares them with the published results,
checks curve/phase identities, counts and selected epoch, sample phase
means and emitted spike sums, and keeps bridge rows separate. It does not
independently revalidate original archive bytes; use the full campaign
analyzer with --campaign-dir for that. It records source CSV/summary hashes,
training pin, report code revision and stage metadata.

Report sections and supporting tables: validation/coverage and scheduler
timing, balanced LR/L1/L2 marginal means, matched single-factor effects
(with signs/counts/SD), conditional L1 changes by seed, adjacent-level
two-factor interactions, selected/final Pareto and tolerance tables,
historical reference comparison, candidate learning curves and hidden/output
spikes, gradient norms/ratios/alignment, scalar losses and quantized weight
movement, class/sample efficiency tails and fractional confusion, persistent
difficult samples, and hardware bridge phase/epoch differences. Dynamic
assessment references measured results, not hardcoded accuracy or spike
values from chat. The reference factor tuple and report candidate rule
(highest selected mean accuracy; higher efficiency on ties) are explicit.
Report tables retain full numeric precision, whereas Markdown is rounded.
No new training, checkpoint policy or acceptable accuracy sacrifice is
approved. The final report is still exploratory under recorded indexing
semantics until the separate indexing audit is resolved; no silent remap.

The synthetic end-to-end report regression exercises real generated
campaign CSVs, sample and confusion summaries, PNG/PDF figure generation,
checksums and rejection of inconsistent source means. Actual report
execution on the preserved workstation data remains to be verified.


## Supplementary analysis (A01–A04)

See [the supplementary findings and local invocation](rsnn_weekend_extended_findings.md). The CPU-only generator consumes the complete sample-enabled derived campaign, writes a new sibling report with robustness frontiers, learning dynamics, gradient projections and effective/master weight movement, and leaves the existing scientific report unchanged. All interpretation is exploratory pending the indexing audit.


## Offline stopping and pruning replay (A06)

See [the local replay protocol](rsnn_weekend_stopping_replay.md). Reuse the pinned offline early-stopping engine, read existing derived campaign tables, and share only the compact generated evidence ZIP. No training or raw-data transfer; results pending operator execution.


## Current work groups and R02 consumer audit

See [E/I/N forward queue](rsnn_research_work_groups.md) for the operator-confirmed input-channel (not class-index) defect and current priorities. Run [the local cross-workstream consumer audit](rsnn_consumer_audit.md) as E01. Preserve historical reports and share only generated evidence.


## E04/E05 preserved-path and companion audit

See [local audit instructions](rsnn_companion_reproducibility.md) for full numerical replay, negative format-boundary tests and local A01–A04 report verification. Keep full replay and reports local; share only the compact audit. [E03 sample difficulty](rsnn_sample_difficulty.md) verified for historical incomplete input representation.


E05 preserved-path numerical reproduction and supplementary report execution verified locally on 2026-12-15; see [E04/E05 evidence](rsnn_companion_reproducibility.md). All 13 numerical files match the original bytes. E06 [optional measured cost analysis](rsnn_campaign_cost.md) prepared; no new GPU runs.


E06 descriptive [measured campaign cost](rsnn_campaign_cost.md) verified: 232.75 primary worker-hours, 5.86 h gradient timer (2.52%, nested in optimization), complete phase timing. No causal overhead or makespan inference. Next [historical HPO scope audit](rsnn_hpo_scope_audit.md) requires completed original group; no new training.
