# E02/R03 — historical grouped HPO export scope audit

After E01/E02 controlled acceptance and E06 cost verification, the remaining
historical question is whether generic grouped HPO and directly exported
trial folders preserve usable provenance and exact metrics. Use a completed,
original group directory, never an active run or a renamed copy. A previous
NNI manager experiment ID need not be the result group directory name.

Find candidate groups locally (read-only):
```bash
ROOT="$HOME/code/tactile_braille_reading"
find "$ROOT/results" -type f -name hpo_summary.json -print0 |
while IFS= read -r -d '' f; do dirname "$(dirname "$f")"; done | sort -u
```

Choose the completed group from the earlier learning-rate HPO if available.
Do not infer completion from hpo_summary.json alone. Set GROUP to its actual
absolute path. From the existing analysis checkout:
```bash
git pull --ff-only origin feature/rsnn-research-followup
python -m pytest scripts/tests/test_audit_rsnn_hpo_scope.py -q
DEST="$ROOT/results/research/rsnn_weekend_20261211"
ES_WT=/tmp/rsnn_es_consumer_c4b82cd8
OUT="$DEST/hpo_scope_audit_$(date +%Y%m%d_%H%M%S)"
python scripts/audit_rsnn_hpo_scope.py --group "$GROUP" \
    --es-checkout "$ES_WT" --output "$OUT" \
&& (cd "$OUT" && sha256sum -c SHA256SUMS --quiet) \
&& (cd "$OUT" && zip -r "$OUT.zip" .) \
&& echo "$OUT.zip"
```

The audit uses the current v1 exporter and pinned ES reader. Temporary
grouped and single-trial exports remain local and are removed after the
audit. Choose a deterministic nonempty trial with exact validation if
possible, or specify --trial. Compare shared physical epoch aliases by
(trial, repetition, epoch) without merging distinct canonical scopes.
Check exact agreement, source/coverage differences, metadata missingness,
declared vs consumer eligibility, and mixed-scope rejection. A direct
trial and grouped export are not independent histories. Missing fields are
not invented; group/direct log discovery may legitimately differ.

Share only audit ZIP and test output. If no completed group exists, record
the real-data subtask blocked and move on; no historical evidence synthesis.
If the exporter/reader rejects an input, report terminal diagnostic after
removing private paths. NNI manager/API/SQLite status and stable canonical
scope across differently exported roots are separate R03 design issues,
not claimed solved by this audit. No SQLite modification, no GPU run,
no policy activation. E04/E07 explicit consumer review remains pending.

## Verified historical HPO audit — 2026-12-15 13:57 CET

Operator reports 2/2 targeted regression tests passed at 683f5cd.
Received `hpo_scope_audit_20261215_135749.zip`, SHA-256
`86b2df838800d7cbfc6ae03fdf424a7c5b694ce4705843c89859fa28d2616867`.
ZIP CRC and both listed checksums verified, no unlisted payloads.
Local exporter and pinned reader execution reported, not independently
re-executed against original result folders here.

| Scope | Conditions | Epochs | Repetitions | Eligible | Producer issues | Consumer issues |
|---|---:|---:|---:|---:|---:|---:|
| Grouped | 88 | 7556 | 256 | 248 | 0 | 8 |
| Direct trial | 1 | 90 | 3 | 3 | 0 | 0 |

Grouped validation sources: 7440 NPZ, 116 rounded log; timing 7300
log_interval and 256 unavailable, no measured_epoch values. 80 conditions
FINAL_SUMMARY_PRESENT, eight UNKNOWN; not authoritative NNI manager status.
All observed epoch/repetition seeds known. All ten audited epoch provenance
fields absent in both scopes. Eight repetitions ineligible; the compact
report does not specify their individual exclusion reasons. Eligibility here
means reader exact-full-budget, not verified compatibility with all ES
policy semantics or a complete HPO ranking.

All 90 shared physical epochs have different canonical scope IDs as expected;
270 shared exact fields agree, no exact conflicts or unmatched epochs.
Mixed scopes rejected. The scoped alias check passed. However grouped
export contains 87 log-derived timing estimates for that trial and direct
export contains none. Source inspection identifies a concrete bug:
discover_non_grid builds logs from the export root, rather than the
physical nested trial path.

## R03 targeted log lookup correction

For the supported original repository layout, map
results/<ordinary> to logs/<ordinary> and results/<group>/<trial> to
logs/<group>/<trial>, independent of export scope. Retain the prior lookup
for nonstandard layouts; do not recursively search for ambiguous trial
names. Keep canonical scope IDs, exact-field priority, schema and
source files unchanged. Add regression tests for group/direct timing
agreement and ordinary/custom layout lookup. No historical timing is
invented or relabeled measured. Re-export the same completed group using
the existing audit command after tests pass; expect 87 direct log_interval
timings, three unavailable, and zero timing-source differences for this
trial, with unchanged exact values and scope rejection. These are expected
results, not yet verified.

R03 remaining: NNI manager/SQLite status ingestion, structured issue
reporting, stable cross-scope identity design and corrected-input
content-addressed provenance. Defer broader changes pending design review;
do not infer historical metadata or merge aliases. E04/E07 explicit consumer
review remains open. No new training or runtime policy.


## Corrected historical scope audit — 2026-12-15 14:00 CET

Received `hpo_scope_audit_corrected_20261215_140002.zip`, SHA-256
`c133cc0716b086739856ab8d16b67b2179e6c47ffda78df0d916d28d804c2c95`.
ZIP CRC and both listed checksums verified, with exactly the three
expected archive members. Pinned reader revision and blob match the
protocol. The operator-local audit reports all scoped checks passed.
The original HPO result folders and temporary exports were not independently
re-executed in chat.

| Metric | Original audit | Corrected audit |
|---|---:|---:|
| Grouped epochs / repetitions | 7556 / 256 | 7556 / 256 |
| Grouped eligible repetitions | 248 | 248 |
| Direct epochs / eligible repetitions | 90 / 3 | 90 / 3 |
| Direct log_interval coverage | 0 | 87 |
| Direct unavailable timing | 90 | 3 |
| Shared physical epochs | 90 | 90 |
| Shared exact field comparisons | 270 | 270 |
| Exact conflicts | 0 | 0 |
| Timing-source differences | 87 | 0 |
| Mixed-scope rejection | passed | passed |

Corrected audit reports no metric-source differences of any kind, no
exact fields available in only one scope, no group-only or direct-only
epochs. All 90 shared physical epoch aliases retain distinct canonical
IDs. Grouped timing remains 7300 log intervals and 256 unavailable.
Recovered direct timing is log_interval, not measured_epoch.
Grouped validation coverage remains 7440 NPZ and 116 rounded-log
observations; direct validation remains 90 NPZ. Eight grouped consumer
issues and zero producer issues remain, with 248/256 eligible repetitions.
All ten audited historical epoch provenance fields remain unavailable.
No inference of NNI manager status or individual exclusion reasons.
The compact report verifies coverage, source labels and exact-field
agreement, not equality of each rounded timing value.

Reported exporter script SHA-256:
`c14078e4b942a34ea83269e3fed2da820a7e7e13cb337e894a4a7149d8d7aa3f`.
Targeted real-data correction verified; post-correction local pytest
terminal output not supplied. Earlier two audit helper tests passed.
No more historical groups required for this scoped acceptance.
E02 complete for tested controlled overlaps and the selected historical
group/direct alias scope. Broader R03 structured issues, NNI manager
ingestion, stable scope identity and corrected-input provenance remain
open design items; do not mark parent R03 complete. E04/E07 explicit
consumer review remains pending. No new training or runtime policy.
