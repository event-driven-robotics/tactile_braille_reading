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
