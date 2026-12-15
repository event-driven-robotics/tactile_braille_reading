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


## E04/E05 verified operator-local results — 2026-12-15 13:49 CET

Received `companion_repro_audit_20261215_134911.zip`, SHA-256
`8971f3051014e53df0f8b05aa7953965d7cade32e9d20312d497d81f662c988c`.
ZIP CRC and both listed SHA-256 checksums verified, no unlisted payloads.
Independently checked every one of the 13 original/replay numerical hashes
against the previously shared campaign ZIP, all eight aggregate/companion
hashes against its summary, all eight extended-report source hashes against
the numerical replay, and stage count totals. The operator-local audit
reports all scoped checks passed. [Health Check 49543487950](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/49543487950)
passed at `4d470deb18650ed924786d5985bc32a63499a532`. Targeted local pytest
output not supplied.

- Original preservation manifest: 2,601 entries verified locally.
- Four strict linked aggregate/companion replays: 372 repetitions, 11,160
  epochs, 1,339,200 validation sample observations (includes 12 bridges).
- Four companion-as-aggregate rejections and one wrong-pair rejection passed.
- Preserved-path full numerical replay: all 12 CSVs and summary.json
  byte-identical to original. Full replay kept locally.
- A01–A04 report: 25 output hashes verified locally, 15 CSVs, four PNG/PDF
  pairs, 19 valid relative links. Report and manifest hashes recorded in
  audit.json. Full report kept locally; no PDF byte-equality claim.

The original archive bytes and full regenerated report were not independently
revalidated in chat; verification here concerns the compact evidence and
its consistency with previous derived artifacts. E05 complete; E04 technical
boundary checks verified. Explicit ES consumer-contract review and E07
handover acceptance remain pending, not automatically closed by these
negative tests. No sample-aware ES support, live stopping or new training.
