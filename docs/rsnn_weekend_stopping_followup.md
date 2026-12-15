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


## Verified local follow-up results — 2026-12-15 12:25 CET

Operator executed at `478fc7d52547c5c7287f6494d8478b77d8641c65`: 2/2 targeted tests passed (existing Typeguard ast.Str deprecation warning); [Health Check 49528513915](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/49528513915) passed. Received only derived evidence `stopping_followup_20261215_122512.zip`, SHA-256 `05ecf740e2751a2dc0c5d0d00d132de67d921ce1d47bc26f8fd301db0e2a1b57`. ZIP CRC and 8/8 listed hashes verified, no unlisted payloads. All three source hashes and replay manifest hash match prior uploaded evidence; all four recorded aggregate hashes match the prior campaign summary. Local script reports strict archive revalidation and reproduction of every pinned-engine replay decision. Original aggregate bytes and replay decisions were not independently rerun in chat.

Independently checked 41,040 unique recorded class comparisons (19 policies x 360 primary repetitions x 6 classes), all 114 class summaries, all 19 worst-class summaries, all 6840 class-mean full/retained accuracies against prior replay rows (max discrepancy 2.22e-16; balanced classes), all six survivor counts and epoch savings, and timing fractions from reported sums. Timing coverage 10,800/10,800 measured epochs; baseline summed epoch-core time 837911.7916 s (232.75 worker-hours), not parallel makespan.

### Individual stopping

Margin10/10: 268 saved epochs (2.48%), 20411.2192 s (5.67 worker-hours, 2.44% measured epoch-core time), mean worst-class regret 1.5718 pp, maximum recorded class regret 75.8333 pp, 10/360 repetitions with at least one class losing >5 pp (10/39 actual stops). Cell117 seed44 recorded H drops from 75.83% to zero. Cell055 seed44 stops26 with zero overall best-accuracy regret (68.75% at both retained/full checkpoints) but recorded J drops 55% to 20%, I drops 78.33% to 57.50%, L improves 47.50% to 100%; retained checkpoint emits 137.475 additional spikes/sample. This is a concrete zero-micro-regret counterexample to class safety, not proof of semantic class identity. Patience20/8 saves 7.85% measured time with 68/360 repetitions having class regret >5 pp and maximum 95.83 pp. Keep repetition-level stopping disabled; no candidate meets combined screening targets, and class risks strengthen that decision.

### Synchronous configuration pruning

All six variants recover all ten full selected-accuracy leaders, zero best-cell accuracy regret. Frontier survival below is selected/final mean accuracy vs spikes and worst-seed accuracy vs spikes respectively.

| Schedule/rule | Epochs saved | Measured time saved | Selected mean/worst | Final mean/worst |
|---|---:|---:|---|---|
| Late / accuracy | 1800 (16.67%) | 16.43% | 4/5, 6/7 | 4/7, 8/9 |
| Late / protected | 1800 (16.67%) | 16.46% | 4/5, 6/7 | 4/7, 8/9 |
| Moderate / accuracy | 1800 (16.67%) | 16.48% | 4/5, 6/7 | 4/7, 8/9 |
| Moderate / protected | 1800 (16.67%) | 16.48% | 5/5, 7/7 | 5/7, 8/9 |
| Aggressive / accuracy | 4500 (41.67%) | 41.45% | 4/5, 5/7 | 4/7, 6/9 |
| Aggressive / protected | 4500 (41.67%) | 41.44% | 4/5, 5/7 | 4/7, 6/9 |

Moderate protected retains cell094 and cell115 instead of cell008 and cell018, with 60 survivors and 38.36 measured worker-hours omitted; all selected frontiers preserved but final mean loses cell110/cell120 and final worst-seed loses cell120. Aggressive protected omits 96.45 measured worker-hours, retains 30 cells, and does not improve frontier coverage over accuracy-only aggressive. Protection at an early rung cannot guarantee preservation of the eventual frontier.

### Decision and handover

A06 exploratory replay and follow-up evidence complete for the original 30-epoch campaign. No further replay parameter tuning on this same dataset recommended. Moderate protected pruning is a candidate for **prospective independent full-budget shadow replay**, not an approved policy; include per-class harm and selected/final mean and worst-seed frontier coverage in the evaluation. Aggressive pruning is a higher-savings comparator, not a recommended deployment default. Coordinate evidence with ES branch; no changes there and no active policy. One split, three seeds, seed/device confounded, unresolved indexing; longer horizons and corrected semantics remain unvalidated. Measured skipped epoch sums are descriptive counterfactual worker time, not causal speedup. R02/R03 and remaining tracker questions remain separate. R07 preserved-path full companion replay invocation remains unconfirmed; original aggregate archive validation is operator-local. No new training or raw-data transfer.
