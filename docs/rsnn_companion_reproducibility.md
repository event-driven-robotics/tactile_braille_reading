# E04/E05 — companion boundary and persistent reproduction audit

E03 is complete within its historical-input scope. The next local audit
addresses the remaining preserved-path reproducibility and companion
separation questions without changing the existing archive formats.

From the existing analysis checkout (same pinned detached ES checkout used
for E01/E02):

```bash
git pull --ff-only origin feature/rsnn-research-followup
python -m pytest scripts/tests/test_audit_rsnn_companion_reproducibility.py -q
ROOT="$HOME/code/tactile_braille_reading"
DEST="$ROOT/results/research/rsnn_weekend_20261211"
ES_WT=/tmp/rsnn_es_consumer_c4b82cd8
OUT="$DEST/companion_repro_audit_$(date +%Y%m%d_%H%M%S)"
python scripts/audit_rsnn_companion_reproducibility.py \
    --campaign-dir "$DEST" --es-checkout "$ES_WT" --output "$OUT" \
&& (cd "$OUT" && sha256sum -c SHA256SUMS --quiet) \
&& (cd "$OUT" && zip -r "$OUT.zip" .) \
&& echo "$OUT.zip"
```

CPU only; needs space for a second complete numerical campaign replay and
the A01–A04 report. Verify the initial preservation manifest and exact
aggregate/companion hashes against the original summary. Reuse the pinned
ES reader to reject each companion passed as a standalone aggregate.
Verify that a mismatched aggregate/companion pairing is rejected by the
sample reader. Execute the full existing campaign analyzer against the
preserved directory, including all 1,339,200 sample observations (primary
and bridge), with --no-plots. Check byte equality of 12 CSVs and summary
against the existing analysis. If equal, generate the A01–A04 report from
the replay and validate its complete SHA-256 manifest, source hashes,
15 CSVs, four PNG/PDF pairs and Markdown links. No claim of byte equality
for timestamped PDF files; no need to reproduce the original plot set here.

Output has audit.json/report.md/SHA256SUMS only. The full numerical replay
and A01–A04 report stay in sibling directories named <audit>_local_replay
and <audit>_local_extended. Do not zip those for sharing. A mismatch is
reported rather than silently accepted; a subprocess failure stops the
audit and leaves local artifacts for diagnosis. Existing inputs unchanged.

E04 scope: archive boundary validation, not sample-aware early-stopping
support or consumer agreement. The proposed contract remains optional
validation-only companion, exact aggregate hash/epoch join and split-scoped
sample identity; no sample-dependent decision rule, no schema merge.
E05 scope: confirm preserved-path execution and local supplementary report;
historical reports remain unchanged, and the operator-confirmed class vs
input-channel clarification supersedes older ambiguous caveats. E07 handover
prepared separately; acceptance from the ES workstream remains pending.
