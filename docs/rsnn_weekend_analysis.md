# R07A-W local campaign analysis

Status 2026-12-15: operator inventory confirms four successful stages and
all four pairs of aggregate/sample exports; actual archives must be validated
locally. Canceled GPU1 single-worker run excluded. Training revision unchanged.
Known zero-/one-based indexing issue being handled separately; no remapping in
this analysis. Results are exploratory under recorded semantics, not evidence
that the target or sample indexing is semantically correct. If the fix changes
training/evaluation semantics, reassess conclusions or rerun as appropriate.

## Run locally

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
