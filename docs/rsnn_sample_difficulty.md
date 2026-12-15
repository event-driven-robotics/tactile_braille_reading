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
