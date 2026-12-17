# R07A-W exploratory scientific findings — 2026-12-15

Source: operator-derived rsnn_campaign_analysis_20261215_083713.zip, produced
at analysis revision 6b9feba771d6661295bedc3910f183b2699ee0db. Reopened ZIP:
CRC check passed. Recomputed statistics from repetition, curve, gradient,
class and sample CSVs. Local strict validation reports all four original
archive/companion pairs passed. Original payload bytes were not independently
rechecked here. 120 unique cells, 360 primary repetitions, 12 separate
hardware bridges, 11160 curve/weight rows, 2604 gradient rows, 89280 unique
selected/final sample observations, 1339200 underlying sample observations
reported validated locally. Selected = last maximum validation accuracy per
seed; final = epoch30. One split, three seeds. Known indexing issue on
separate branch remains unresolved for these results: exploratory under
recorded semantics, no target/ID shifts, no test selection.

## Balanced factorial marginal means

Equal weight to each primary repetition; means over tested factor levels,
not estimates of a continuous response or a population confidence interval.

| L1 | Selected accuracy % | Selected spikes | Final accuracy % | Final spikes |
|---:|---:|---:|---:|---:|
| 0 | 69.42 | 954.95 | 64.09 | 916.98 |
| .0015 | 70.97 | 936.89 | 66.21 | 904.25 |
| .015 | 69.37 | 946.29 | 64.86 | 931.54 |
| .15 | 68.60 | 751.72 | 63.70 | 691.82 |

| L2 | Selected accuracy % | Selected spikes | Final accuracy % | Final spikes |
|---:|---:|---:|---:|---:|
| 0 | 63.05 | 2148.04 | 57.43 | 2179.43 |
| .001 | 70.44 | 1074.33 | 65.30 | 986.68 |
| .003 | 70.82 | 734.97 | 66.61 | 647.18 |
| .01 | 72.12 | 312.33 | 67.03 | 295.16 |
| .02 | 71.53 | 217.65 | 67.20 | 197.28 |

| LR | Selected accuracy % | Selected spikes | Final accuracy % | Final spikes |
|---:|---:|---:|---:|---:|
| .01 | 74.06 | 453.01 | 70.88 | 459.24 |
| .03 | 79.59 | 571.60 | 76.21 | 559.12 |
| .05 | 77.19 | 647.65 | 72.31 | 665.11 |
| .07944159 | 72.97 | 707.45 | 69.22 | 698.20 |
| .12 | 64.34 | 929.51 | 59.33 | 850.88 |
| .20 | 49.40 | 2075.56 | 40.33 | 1934.35 |

Paired final differences (one factor changes; fixed other factors and seed):
L1=.0015 vs 0: +2.118 pp and -12.73 spikes, improved accuracy 51/90,
fewer spikes 45/90. L1=.015 vs 0: +.766 pp and +14.56 spikes; L1=.15 vs 0:
-.391 pp and -225.17 spikes, fewer spikes 73/90. L2=.02 vs 0: +9.767 pp
and -1982.16 spikes (all 72/72 reduce spikes, 52/72 improve accuracy).
L2=.02 vs .01: +.176 pp and -97.89 spikes on average, 59/72 reduce spikes,
33/72 improve accuracy. L2 is the stronger efficiency lever over this
grid; L1 cannot be declared redundant. These are descriptive matched
contrasts, not 90 or 72 independent dataset replicates.

## Promising region and interaction

All five selected Pareto points use L2=.02. Highest selected mean
cell_030: LR=.03 L1=.0015 L2=.02, 84.7685% and 219.25 spikes/sample.
Final 81.4815%, 194.1694 spikes (147.05 hidden, 47.1194 output). Selected
seed42/43/44 accuracy 90.4167/83.75/80.1389%, epochs24/30/22.
Highest final mean cell_034: LR=.03 L1=.015 L2=.01, 82.3704% and
274.2333 spikes. Cell_030 is the minimum-spike cell within 1 or 2 pp
of the best final accuracy, and within 0/1/2 pp of best selected accuracy.
Compared with previous LR=.07944159 L1=.0015 L2=.01 reference reproduced
in this grid (selected79.9074%/252.8611, final79.1667%/241.8333), cell_030
improves both means. No new checkpoint policy or deployable weights.

At LR=.03 L2=.02, final L1=0/.0015/.015/.15 means are
71.6204/81.4815/81.3426/73.0324% and
265.4056/194.1694/203.6611/177.2333 spikes. In the .0015 vs 0 contrast,
seed42 final accuracy +23.333 pp, seed43 +6.389 pp, seed44 -.139 pp;
spikes -217.783/+13.192/-9.117. Interaction and seed dependence matter.
At this same LR, L1=0 peaks in final accuracy at L2=.003 (79.398%),
whereas L1=.0015 peaks at L2=.02. Strong L1=.15 can reduce activity but
is not uniformly beneficial.

Candidate cell_030 median weighted first-batch L1/classification gradient
ratio input/recurrent .000403/.000367, L2/classification .327620/.263857
(21 sampled batches). Across grid at L2=.02, input medians for L1=.0015/
.015/.15 are .000446/.004414/.044506. Relative gradient magnitude is not
a causal measure of final learning effect or Adamax update dominance.

Cell_030 final output share 24.27%; output spikes are not the majority.
Pooled descriptive p95 of 360 selected/final sample-seed observations
338/275.1 spikes respectively; samples repeated across seeds, not
independent. Recorded class J remains weakest (selected 71.11%, final
55.00%); class semantics conditional on indexing audit.

## Hardware bridges

All 624 numeric selected/final bridge differences (52 metrics x12) are
zero; 360 paired epoch curve rows agree exactly on all non-gradient numeric
learning fields compared. Gradient durations differ; small floating-point
gradient scalar differences: maximum absolute component/total norm
difference 9.10e-13, cosine difference 7.22e-16, residual difference
1.31e-12. This supports local numerical reproducibility, not bitwise
weight equivalence or general hardware invariance. GPU/seed main effects
remain confounded outside the bridges.

## Next decision gate

No additional training launched. Once indexing impact is established,
consider targeted LR .02-.05, L1 0/.0015/.015 (plus intermediate doses),
L2 around and beyond .02 with matched controls; no new grid approved yet.
Check robustness, class safeguards and selected vs final trade-off;
additional seeds/splits and actual checkpoint retention before deployment.
Alternative output-inclusive and global penalties remain proposals.
