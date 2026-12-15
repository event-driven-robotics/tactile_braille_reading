# E02: genuine overlapping snapshot reconciliation

E01 passed for four complete controlled campaign archives. E02 now tests
actual partial/final schema-v1 exports from the **same experiment scope**,
not two campaign stages and not identical archive copies. Prefer the
December 10 six-class pilot exports (earlier partial and final), if still
preserved. Historical NNI API ZIPs may not be v1 and are out of scope here.
No new training or export modifications.

From the research analysis checkout:
```bash
git pull --ff-only origin feature/rsnn-research-followup
python -m pytest scripts/tests/test_audit_rsnn_snapshot_overlap.py -q
ROOT="$HOME/code/tactile_braille_reading"
DEST="$ROOT/results/research/rsnn_weekend_20261211"
ES_WT=/tmp/rsnn_es_consumer_c4b82cd8
# Locate preserved snapshots locally; choose at least two of the same experiment.
find "$ROOT/results" /tmp -type f -name 'rsnn_research*.zip' 2>/dev/null
# Set PARTIAL and FINAL to the actual local paths before executing.
OUT="$DEST/snapshot_audit_$(date +%Y%m%d_%H%M%S)"
python scripts/audit_rsnn_snapshot_overlap.py --snapshot "$PARTIAL" "$FINAL" \
    --es-checkout "$ES_WT" --output "$OUT"
(cd "$OUT" && sha256sum -c SHA256SUMS --quiet)
(cd "$OUT" && zip -r "$OUT.zip" .)
echo "$OUT.zip"
```

The same pinned clean ES checkout from E01 is reused. The script refuses
identical bytes, mixed scope, no overlapping canonical epochs, and no
epoch/metric-source evolution. It uses the pinned reader to verify
archive checksums, normalize allowlisted fields and reconcile snapshots;
independently checks the epoch union, canonical identities, metric source
priority and values, missingness, exact-conflict/producer-rejection
quarantine and full-budget eligibility invariants. Reports source
coverage and observed metadata gaps, not raw records. Reverse argument
order is checked under the reader's deterministic path ordering, not
arbitrary merge commutativity. If consumer rejects combination, retain
compact evidence and inspect local terminal diagnostic. Synthetic tests
cover rounded-to-exact replacement and sticky exact conflict quarantine.

Share only the resulting ZIP (audit.json/report.md/SHA256SUMS) and pytest
output. If genuine snapshots are no longer available, mark real E02 overlap
blocked and proceed to E03; do not fabricate historical evidence. Historical
NNI API/grouped scope, producer issue structure, content-addressed input
provenance and companion agreement remain separate. No runtime policy
activation or raw transfer.


## E02 verified genuine controlled overlap — 2026-12-15 13:38 CET

Operator 2/2 tests passed at dee95f0; Health Check [49540935896](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/49540935896) passed. Received snapshot_audit_20261215_133806.zip (SHA-256 a053572086b518b34337c41b3be44257afab429e2aa9d2900f3215a40371870a); CRC, both output checksums and count sums verified. Four genuine snapshots of controlled_rsnn_20261210_112212_827979_545064: 635/708/810/810 observed epochs, 20/21/27/27 exact full budgets. Reconcile 2963 epoch occurrences to 810 unique epochs and all 27 eligible repetitions. All 810 overlap; 6138 missing-to-available and 297 rounded-to-exact field reconciliations, 141724 reported checks, zero mismatches, conflicts, producer rejections or consumer issues; reversed argument order invariant. Older schema-v3 epoch repository_commit/split_fingerprint/dataset_identifier absent even in final exports; do not infer missing values. Verified derived evidence only; underlying archives and merge decisions executed locally, not independently rerun in chat. Genuine controlled snapshot subtask complete, historical NNI/grouped provenance remains open. E03 next.
