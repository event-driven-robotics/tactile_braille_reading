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
