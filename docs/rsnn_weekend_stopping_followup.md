# A06 follow-up: recorded class safety, measured timing and efficiency-aware pruning

First replay evidence `stopping_replay_20261215_121850.zip`: ZIP CRC and
11/11 checksums verified. All 19 policy summaries' savings, mean/p95 regret,
>5 pp counts and Spearman correlations reproduced from 6840 derived rows
with round-trip float parsing. Pruning savings/top-ten survival checked;
no original archives or causal decisions independently rerun in chat.
Health Check 49527481375 passed at 59c86cd.

No individual policy meets the four screening targets. First-best oracle
saves 1683/10800 (15.58%) with zero observed accuracy regret. Margin10/10
saves 268 epochs (2.48%), 11/39 false stops, five >5 pp, maximum 12.22 pp
(cell042 seed44, stop16, full best30; +215.96 spikes at retained checkpoint).
All three pruning schedules retain all ten full selected-accuracy leaders
and all five previously shortlisted cells; aggressive saves 4500/10800
(41.67%), retains 30 cells. But each loses cell115, one of five full
selected mean-accuracy/mean-spike Pareto points; aggressive also loses
cell070 from the seven worst-seed-accuracy/spike frontier points.
Do not approve active stopping/pruning from these results.

## Local follow-up

Use the existing research analysis checkout and pinned ES Git object.
Read original aggregate archives only on the workstation, revalidate their
hashes against the existing derived summary and use the strict stage reader.
Recompute all replay decisions with the pinned engine and compare to prior
evidence. Obtain recorded six-class accuracy and measured epoch-core timing
at all epochs, not just selected/final. No sample companion payload read.

```bash
ROOT="$HOME/code/tactile_braille_reading"
DEST="$ROOT/results/research/rsnn_weekend_20261211"
REPLAY="$DEST/stopping_replay_20261215_121850"
OUT="$DEST/stopping_followup_$(date +%Y%m%d_%H%M%S)"
git fetch origin feature/rsnn-early-stopping
python -m pytest scripts/tests/test_analyze_rsnn_stopping_followup.py -q
python scripts/analyze_rsnn_stopping_followup.py --campaign-dir "$DEST" --replay "$REPLAY" --output "$OUT"
(cd "$OUT" && sha256sum -c SHA256SUMS --quiet)
(cd "$OUT" && zip -r "$OUT.zip" .)
echo "$OUT.zip"
```

Share only the derived output ZIP and test output. Six CSVs plus report,
provenance and checksums; no raw epoch curves, sensor data, weights, test data
or sample identities. Recorded class semantics conditional on indexing audit.
Measured host epoch-core durations are summed worker time, not parallel
makespan, and not a causal estimate of time under a different scheduler.
Missing timing is excluded and coverage is explicit.

Compare the same three pruning schedules using the accuracy baseline and
a new illustrative rule: retain the entire current prefix mean-accuracy/
mean-spike Pareto frontier, then fill remaining nominal slots by accuracy
including exact boundary ties. Actual survivor count may exceed nominal
cap. Prefix scores use each seed's latest tied best checkpoint. Full selected
and final mean- and worst-seed-accuracy/spike frontiers are evaluated only
after replay. New rule is exploratory, not a frozen policy, and must be
evaluated on independent full-budget data after indexing is resolved.

## Tracker alignment

R02 adapter acceptance and overlapping-snapshot reconciliation still need
separate cross-workstream verification. R03 historical NNI metadata and
identity gaps remain separate; this script verifies existing archive hashes
but does not alter export schema. R05 existing campaign timing can describe
observed cost, not quantify causal telemetry overhead or select a permanent
concurrency default; controlled repetitions require approval. R06 adapter
agreement and semantic sample work remain open. R07 preserved-path replay
invocation and indexing impact remain open; no new training. R09 schedules
deferred until scientific question and new experiments approved. R10 CI
and handover ongoing. Prioritize A06 follow-up now; no parallel scope expansion.
