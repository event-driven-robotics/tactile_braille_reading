# E06 — measured campaign cost and instrumentation timing

Optional offline follow-up, after E05 reproducibility closure. Use existing
aggregate archives only for timing; verify companion hashes and sizes
without opening their sample payloads. No new GPU runs or raw transfer.

```bash
git pull --ff-only origin feature/rsnn-research-followup
python -m pytest scripts/tests/test_analyze_rsnn_campaign_cost.py -q
ROOT="$HOME/code/tactile_braille_reading"
DEST="$ROOT/results/research/rsnn_weekend_20261211"
OUT="$DEST/campaign_cost_$(date +%Y%m%d_%H%M%S)"
python scripts/analyze_rsnn_campaign_cost.py --campaign-dir "$DEST" --output "$OUT" \
&& (cd "$OUT" && sha256sum -c SHA256SUMS --quiet) \
&& (cd "$OUT" && zip -r "$OUT.zip" .) \
&& echo "$OUT.zip"
```

Share only the derived output ZIP and pytest output. Five grouped CSVs,
report.md, provenance.json and SHA256SUMS; no per-epoch trajectories.

Validate original aggregate/companion hashes, complete stages, canonical
epoch identities, measured epoch provenance and sampling masks. Report
10,800 primary and 360 bridge epochs separately; 2,520 primary and 84 bridge
gradient observations. Compare summed epoch-core time, optimization and
validation durations, explicitly timed component-gradient measurements,
sampled vs unsampled epochs and early/middle/late windows. Missing phase
timings stay missing, with per-field and paired-denominator coverage. Stage
wall time, epochs/min and archive byte sizes are recorded separately.

Gradient measurement time is already contained in optimization timing;
do not add it to total time or interpret its removal as causal speedup.
Sample/weight telemetry lacks separate timers. Stage overlap, concurrency,
seed/device association and training phase confound observed timing
comparisons. No GPU energy, utilization, temperature, memory peak or
permanent concurrency-default conclusions. Controlled repeated benchmarks
remain N04 if later approved. E06 is descriptive and independent of the
input-channel fix. E02 historical/grouped NNI and E04/E07 consumer review
remain open.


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
