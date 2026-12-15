# Early-stopping handover: permanent local evidence registry

2026-12-15. All experimental files remain on the workstation, beneath
ignored results/ paths or their original local experiment directories.
GitHub carries code and documentation, not the experimental payloads.
The new agent should use the existing operator-local analysis workflow.

## Already preserved (operator confirmation)

Weekend campaign: `$HOME/code/tactile_braille_reading/results/research/rsnn_weekend_20261211/`.
Original preservation manifest 2601 entries; full preserved-path replay
verified (13 numerical artifacts byte-identical). See
[weekend analysis](rsnn_weekend_analysis.md) and
[reproduction evidence](rsnn_companion_reproducibility.md).

Additional local root:
`$HOME/code/tactile_braille_reading/results/research/early_stopping_handover_20261215/`.

The operator reported copying and comparing these nine files from /tmp
into snapshots/:

- rsnn_research_20261210_141847.zip
- rsnn_research_20261210_144543.zip
- rsnn_research_final_20261210_153300.zip
- rsnn_research_final_20261210_154415.zip
- rsnn_analysis_20261210_114743.zip
- rsnn_analysis_20261210_131654.zip
- rsnn_analysis_20261210_144543.zip
- rsnn_analysis_final_20261210_153300.zip
- rsnn_analysis_final_20261210_154415.zip

A consistent SQLite backup of the stopped NNI experiment tvm4lyk7 was
made with the SQLite backup API, read-only source, and integrity_check.
Location: nni_manager/tvm4lyk7/db/nni.sqlite under the additional root.
The operator verified its 10-entry SHA256SUMS (nine ZIPs and the database),
approximately 20 MiB total, and reported a clean repository status.
This is operator-reported preservation, not an independent inspection of
the files by the agent. Preserve the first manifest when extending it.
The earlier historical NNI snapshot ZIPs and multiclass_data.zip were
not found by the initial /tmp glob; do not claim those bytes were saved.
The database and original HPO result directories enable new derived
exports, not necessarily reconstruction of an exact old snapshot.

## Additional evidence identified by the operator's inventory

Pending copy and verification:

- Remaining NNI SQLite databases: 803vd1kl, k2cwznva, zbon1ymr.
  Source: $HOME/nni-experiments/<id>/db/nni.sqlite. Use read-only SQLite
  backup and integrity check; do not restart NNI or change original DBs.
  Map experiment IDs to result-group names using the actual saved trial
  command, not timestamps. Manager status events are historical records,
  not proof of currently live workers.
- /tmp/rsnn_benchmarks_20261210_153659 and
  /tmp/rsnn_concurrency_20261211_084724: benchmark reports, manifests,
  numerical summaries, resource/timing evidence.
- /tmp/rsnn_gradient_smoke_20261211_102928 and
  /tmp/rsnn_sample_smoke_20261211_100739: initial instrumentation smoke
  evidence; check directory sizes and contents, preserve reports and
  associated unique artifacts.
- /tmp/rsnn_joint_regularization_20261211_113959,
  /tmp/rsnn_joint_regularization_parallel_20261211_114532,
  /tmp/rsnn_joint_snapshot_DfBmi5: joint-grid planning/snapshot artifacts;
  check sizes, preserve unique contents if practical.
- /tmp/rsnn_benchmark_plan.json, /tmp/rsnn_weekend_inventory.json,
  /tmp/analyze_controlled_rsnn.py, /tmp/monitor_controlled_rsnn.py,
  /tmp/monitor_rsnn.py, /tmp/plan_rsnn_benchmarks.py,
  /tmp/braille-hpo-debug.log: historical helper/config/debug evidence.
  These are archival copies, not authoritative current executable code.
  Keep logs and database contents local (potentially sensitive, may
  include test diagnostics).

Original HPO results remain under results/hpo_lr_* and associated logs
under logs/hpo_lr_*; keep them. The four known HPO directories are:
hpo_lr_20261209_123456_511259_3789244,
hpo_lr_20261209_132448_027794_3812467,
hpo_lr_20261209_133028_584690_3815757,
hpo_lr_20261209_153622_422592_3885273.
Do not duplicate the already archived weekend campaign or remove original
data. Check historical pilot result/log locations too. Preserve
independent backups on institutional storage if available.

## NNI replay from the backup

From an analysis checkout containing scripts/analyze_training_hpo.py:

```bash
ROOT="$HOME/code/tactile_braille_reading"
DEST="$ROOT/results/research/early_stopping_handover_20261215"
python scripts/analyze_training_hpo.py \
    --experiment-id tvm4lyk7 \
    --nni-root "$DEST/nni_manager" \
    --results-root "$ROOT/results" \
    --output "$DEST/hpo_reconstruction_$(date +%Y%m%d_%H%M%S)"
```

This is an optional future reconstruction from the backed-up database
and original local histories, not required to complete the storage task.
Use validation-only fields for policy analysis; do not share raw
database, raw archives or held-out test data. Review actual CLI and
cohort semantics before using results.

## Worktree safety

Operator's inventory showed the local early-stopping branch in
$HOME/code/tactile_braille_reading_early_stopping at 42cf28b, while the
verified remote ES handover head was c4b82cd. The relationship is unknown
until fetching and comparing the local and remote refs. Preserve any
local-only commits or uncommitted changes before integration. Do not
reset, force-push, prune or remove worktrees. The local analysis checkout
was detached at 6db9280; remote research head was 0d813a6 before this
documentation update. Pinned worktrees are not a substitute for keeping
committed Git objects and persistent experimental artifacts.

## Remaining acceptance

Copy the additional evidence to the ignored handover directory, verify
byte equality and SQLite integrity, record the NNI ID/group mapping and
worktree status, and generate an updated SHA256SUMS while retaining the
initial one. Do not overwrite differing existing files. Report missing
or changed sources rather than synthesizing historical records. Pending
operator evidence. No training, stopping/pruning activation, branch merge,
or cleanup performed by this preservation task.
