# E03 — systematic sample difficulty and learning persistence

The operator confirmed the input-channel defect does not affect class
identity. Analyze the existing incomplete-input representation; corrected
inputs may change which samples are difficult. No raw-data transfer or GPU
training. Use the existing sample-enabled derived campaign, not new exports.

```bash
git pull --ff-only origin feature/rsnn-research-followup
python -m pytest scripts/tests/test_analyze_rsnn_sample_difficulty.py -q
ROOT="$HOME/code/tactile_braille_reading"
DEST="$ROOT/results/research/rsnn_weekend_20261211"
OUT="$DEST/sample_difficulty_$(date +%Y%m%d_%H%M%S)"
python scripts/analyze_rsnn_sample_difficulty.py --analysis "$DEST/analysis" --output "$OUT" \
&& (cd "$OUT" && sha256sum -c SHA256SUMS --quiet) \
&& (cd "$OUT" && zip -r "$OUT.zip" .) \
&& echo "$OUT.zip"
```

Share only ZIP and test output. Eight derived CSVs, Markdown, provenance and
checksums. Source IDs/scores and individual repetition-level sample predictions
stay local. Rank-only profiles contain class and within-class rank (not
a dataset ID); they are not a formal anonymity guarantee.

Checks: strict campaign identity/coverage, primary vs bridge role,
sample membership/class labels, selected/final checkpoint identities,
reconstruct expected tie credit, margin and spike totals from score vectors,
compare phase means to curves and class means/counts to per_class.csv,
validate persistence bounds and selected/final compatibility. Original
sample companion validation remains upstream.

Questions:
- Which classes and samples remain difficult across all 120 cells and
  three seeds? Descriptive mean credit, <=50% and <=25% thresholds,
  per-sample seed and cell ranges, and number of difficult cells.
- Do selected and final checkpoints exhibit similar difficulty patterns?
- Are difficult samples consistent across seeds, including within a cell?
  Spearman with average ties and undefined constant vectors kept missing.
- Does difficulty persist throughout training? Mean epoch credit,
  zero/unique-correct fractions, never-correct repetition fraction.
  Existing persistence table does not encode order of learning events.
- Which class pairs are confused? Fractional winner confusion per phase.
- How sensitive are individual samples to LR/L1/L2? Balanced marginal
  factor-level ranges and class summaries, descriptive not causal.
- Which classes benefit or suffer in cell035/034/055/069 relative to
  cell030? Matched sample-level credit deltas aggregated by class.

One split, repeated observations of the same 120 samples, seed/device
association, selected-checkpoint optimism, grid-dependent weighting and
historical input defect. Do not treat 1.296 million sample-epochs as
independent samples. No claim of intrinsic difficulty, sensor-channel
mechanism or corrected-input transfer. No test-set use or new policy.
