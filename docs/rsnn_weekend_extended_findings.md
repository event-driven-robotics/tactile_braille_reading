# R07A-W supplementary scientific analysis

Status: exploratory under recorded indexing; the original report is preserved.
No training, optimizer, loss, early-stopping or checkpoint policy changes.

## Run locally

From the research follow-up analysis checkout, with the existing persistent
campaign (Python 3.11+, pandas, NumPy, Matplotlib; no GPU):

```bash
ROOT="$HOME/code/tactile_braille_reading"
DEST="$ROOT/results/research/rsnn_weekend_20261211"
OUT="$DEST/extended_analysis_$(date +%Y%m%d_%H%M%S)"
python scripts/analyze_rsnn_campaign_extended.py --analysis "$DEST/analysis" --output "$OUT"
(cd "$OUT" && sha256sum -c SHA256SUMS --quiet)
(cd "$OUT" && zip -r "$OUT.zip" .)
```

Open `report.md` alongside its figures and tables. This is a self-contained
supplement to `scientific_report_20261215_094123`, not a replacement. Output
must be a new directory outside the analysis source. The tool uses complete
sample-enabled derived tables, validates primary coverage, identities,
selection, phase means and recorded class/sample reconstruction, and writes
source and script SHA-256, training revision, stage metadata and dependency
versions. It does not validate original training archives or indexing semantics.

## A01 — robustness-aware frontiers

Report selected and final mean accuracy, minimum across three seeds, seed SD,
minimum across all 18 recorded class-seed accuracies, mean and pooled p95
hidden+output spikes/sample. The p95 is over 360 repeated sample-seed
observations per cell/phase, not independent samples. Five separate 2D
frontiers (mean accuracy vs mean/p95 spikes, worst seed vs mean/p95 spikes,
worst class-seed vs mean spikes); maximize accuracy and minimize activity,
retain exact ties. No approved deployment tolerance or weighted score.

## A02 — learning and ranking

Last ten epochs (21–30): mean, sample SD, least-squares slope of accuracy and
activity, separate hidden/output activity; peak-to-final drop, first threshold
crossings (60/70/80%, missing if never reached), discrete mean accuracy over
30 epochs. Fixed epoch ranks for all 30 budgets; Spearman final accuracy rank
agreement and leave-one-seed-out best-cell rank (retain numerical ties). These
are retrospective descriptive comparisons, not a stopping policy or new split.

## A03/A04 — gradient and quantized weight diagnostics

Windows 1–10, 11–20, 21–30. For input/recurrent/output matrices, derive the
weighted L1/L2 relative norm and signed projection onto classification
(normalized by classification norm); zero weighted penalty contributes zero
when classification norm is positive; undefined nonzero direction remains
missing. Combined projection adds L1 and L2, not optimizer updates. Retain
classification norm and valid counts; very small denominators can produce
extreme ratios. First-batch gradient snapshots only (7 per repetition).
Quantized effective changed fraction, effective/master absolute movement and
master relative L2 movement are epoch endpoint measurements, not step-level
updates. Median within repetition/window, then median across seeds by cell;
separate within-seed Spearman associations with late temporal SD, peak drop
and final accuracy. These are exploratory associations, not causal estimates;
no p-values, no independent epoch replication, no hardware energy inference.

## Preliminary results on uploaded derived campaign and replay

All 12 CSVs and summary JSON match byte-for-byte; original payloads unavailable
for independent validation. Full supplementary analysis executed on both.
Final cell035 (.03/.015/.02): 81.34% mean, 78.61% worst seed, 51.67% worst
recorded class-seed (highest of grid), 203.66 mean and 278.05 p95 spikes.
Cell030 (.03/.0015/.02): 81.48%, 74.44%, 22.50%, 194.17/275.10 spikes.
Cell034 has highest final mean 82.37%; cell055 offers 79.81%/169.53 spikes.
Cell035 peak-to-final mean drop .23 pp vs 3.29 for cell030; 131/360 repetitions
lose >=5 pp and 77 select epoch 30. Final rank Spearman .553/.681/.536 across
seed pairs. Leave-seed42-out ties cell030 and cell035 (held ranks 9 and 11).
Cell035 late input L2 projection median -.163 vs -.079 for cell030; late
input effective turnover .267 vs .281. This is descriptive and does not
establish causality or a schedule recommendation.

One split, three seeds, seed/device confounded outside bridges; no test data.
A05 semantic sample difficulty deferred to indexing audit; A06 formal
checkpoint/early-stopping replay requires coordination with separate workstream.
No further training approved. Reevaluate after indexing impact is established.


## Operator-local reproduction verification

A01–A04 report regenerated from a strict preserved-path numerical replay; all 13 source campaign files byte-identical, 25 supplementary output checksums, 15 CSVs, four PNG/PDF pairs and 19 Markdown links verified locally. See [E04/E05 audit evidence](rsnn_companion_reproducibility.md). E05 complete. Earlier class-index caveats superseded by operator confirmation: defect is in input channels, not class identity; no corrected-input transfer claim.
