# R07A-W retrospective stopping-policy replay (A06)

Status: operator-local execution pending. Research only; no policy activation.
Coordinates with [the ES branch plan](https://github.com/event-driven-robotics/tactile_braille_reading/blob/c4b82cd83d6e68657a49bf0ee80b9b48b563fcc0/docs/early_stopping_research_plan.md).

## Local execution and evidence handover

Use an existing isolated checkout of `feature/rsnn-research-followup`.
Do not change the indexing-fix or training worktree. Fetch the ES branch so
the pinned commit is available locally; no checkout switch or merge needed.

```bash
git fetch origin feature/rsnn-early-stopping
python -m pytest scripts/tests/test_analyze_rsnn_campaign_stopping.py -q
ROOT="$HOME/code/tactile_braille_reading"
DEST="$ROOT/results/research/rsnn_weekend_20261211"
OUT="$DEST/stopping_replay_$(date +%Y%m%d_%H%M%S)"
python scripts/analyze_rsnn_campaign_stopping.py --analysis "$DEST/analysis" --output "$OUT"
(cd "$OUT" && sha256sum -c SHA256SUMS --quiet)
(cd "$OUT" && zip -r "$OUT.zip" .)
echo "$OUT.zip"
```

Share only the resulting compact ZIP and pytest/CLI evidence, not the original
archives, raw curves, sample journals, sensor data, weights, or test outputs.
The ZIP contains Markdown, nine derived evidence CSVs, policy and source
provenance and checksums. It has no raw trajectories or sample identities.
Use Python 3.11+, pandas, NumPy; CPU only. Output must be a new directory
outside the source analysis. No environment changes or GPU resources required.

## Policy compatibility

Load the existing pure offline engine from Git commit
`c4b82cd83d6e68657a49bf0ee80b9b48b563fcc0`, blob
`21d15ad4e3dc022a83d1605dc961f62fa1f08d2a` after verifying the Git blob
hash; no copied/modified decision engine, training imports or live hook.
Reproduce the existing expected-accuracy candidate grid: full, fixed
10/15/20/24/25, patience/dual/margin at warmup/patience 10/10, 15/10,
20/8, 25/5, and uniform guard (19 policies total). All defaults are the
pinned Policy defaults. Legacy comparator inapplicable. Full-budget and
noncausal first-best oracle distinguish practical policies from hindsight.
Calibration/screening only, not independent validation or a frozen policy.

## Input and metrics

Read only summary.json, repetitions.csv and curves.csv from the already
strict-validated campaign. Validate training pin, recorded dataset hash,
stage/factor/seed/epoch coverage and exact latest/first best, phase values
and all required finite observations. Primary 360/10,800; exclude 12 bridges.
No sample data, raw payloads or test fields. Use exact float round-trip
parsing, preserve ties and original indexing. Evaluate causal prefixes only.
Report saved epochs, mean/p95/max regret, any and >1/2/5 pp false stops
(all-run and actual-stop denominators), macro/NLL/margin and total emitted
spike deltas at retained vs original checkpoints. Keep all three seeds.
Condition ranking: mean best expected accuracy, average-rank Spearman,
top-10 recall with all exact boundary ties, worst full-accuracy regret among
tied replay winners, per-condition/seed/factor results and false-stop rows.
Targets carried from ES plan: 25% epoch reduction, <=1 pp mean regret,
Spearman >=.95, >=90% top-ten recall. Not activation criteria; inspect tail
and subgroup harm even if targets pass. No p-values or independence claims.

## Separate retrospective pruning comparison

Three illustrative synchronous schedules fixed before replay:

| Name | Rungs (epoch, nominal survivors) |
|---|---|
| late | (20,60) |
| moderate | (15,90), (25,60) |
| aggressive | (10,60), (20,30) |

All active cells evaluate all three seeds to each rung; rank by mean prefix
maximum; keep all exact boundary ties. Survivors run to epoch30; eliminated
cells never resume. Report saved epochs, top-ten survival, lost shortlist,
winner regret and rung evidence. This does not reproduce ASHA/TPE, scheduling
or wall time, and does not authorize actual pruning or change HPO objectives.

## Limits and decision gate

Derived curve CSVs lack per-epoch timing and class vectors. No estimates of
worker time/makespan or class safety at arbitrary checkpoints; macro is not
worst-class accuracy. Those require a later local archive-based analysis
if justified. Source archive validation remains upstream; original payloads
not revalidated by this script. One split, three seeds, seed/device association,
30 epochs, unresolved indexing. No extrapolation to corrected semantics,
longer training, new splits, e-prop or deployment. Review replay results
before considering independent full-budget validation or selecting a policy.
ES branch owns engine and eventual runtime integration; A06 here is only
campaign evidence. Adapter acceptance (R02) and arbitrary overlapping snapshot
reconciliation are separate open milestones. No branch merge or GPU run.


## Follow-up

Initial replay evidence verified; see [class safety, timing and efficiency-aware pruning](rsnn_weekend_stopping_followup.md) for the next local analysis and findings.
