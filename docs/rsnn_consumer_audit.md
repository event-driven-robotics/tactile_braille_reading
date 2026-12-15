# R02 / E01: local cross-workstream consumer audit

Use the exact ES consumer revision c4b82cd83d6e68657a49bf0ee80b9b48b563fcc0 in
an isolated detached worktree. This is the existing consumer, not a copied
or modified adapter. No merge, policy activation, or training.

From the research analysis checkout:
```bash
git fetch origin feature/rsnn-early-stopping
ES_SHA=c4b82cd83d6e68657a49bf0ee80b9b48b563fcc0
ES_WT="/tmp/rsnn_es_consumer_${ES_SHA:0:8}"
git worktree add --detach "$ES_WT" "$ES_SHA"
python -m pytest scripts/tests/test_audit_rsnn_consumer.py -q
ROOT="$HOME/code/tactile_braille_reading"
DEST="$ROOT/results/research/rsnn_weekend_20261211"
OUT="$DEST/consumer_audit_$(date +%Y%m%d_%H%M%S)"
python scripts/audit_rsnn_consumer.py --campaign-dir "$DEST" --es-checkout "$ES_WT" --output "$OUT"
(cd "$OUT" && sha256sum -c SHA256SUMS --quiet)
(cd "$OUT" && zip -r "$OUT.zip" .)
echo "$OUT.zip"
```
If the ES worktree already exists at the clean pinned revision, reuse it
rather than recreating it. Share only the report ZIP and test output.
The consumer's intermediate full snapshot and replay JSON live in a local
temporary directory and are removed after the audit. No source modifications.

For each of four aggregate archives, verify its hash against the existing
campaign summary, run strict producer-side validation, run the pinned
consumer CLI, compare canonical epoch and repetition identities, eligibility,
required exact validation/class/timing metrics and available provenance,
then independently reconstruct 19 policy decisions and selected checkpoints
from strict source rows, including class and macro regret. Expected coverage:
372 repetitions / 11,160 epochs (including 12 bridges, kept in separate
experiment scopes), 7,068 policy outcomes. Bridges are not extra seeds for
scientific grid rankings. No test fields are accepted in consumer epoch rows.
Duplicate initial archive checks idempotence; deliberately combining two
distinct stage scopes must fail. Report per-field comparison counts and
mismatch counts, not raw records. Consumer failure is recorded as evidence,
not interpreted as successful acceptance.

The identical-file duplicate check does not replace actual overlapping
partial/final snapshots, and no generic historical NNI or companion contract
acceptance is claimed. These remain E02/E04. Original input-channel defect
does not affect the purpose of this software interoperability check. The
operator confirms class identity/indexing correct; scientific transfer to
corrected inputs remains unvalidated. No new training.

## E01 verified operator-local results — 2026-12-15 13:29 CET

Operator 2/2 targeted tests passed at 9ed11ac (existing Typeguard ast.Str
deprecation warning). Health Check [49530412848](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/49530412848)
passed. Received consumer_audit_20261215_132958.zip, SHA-256
cba7bd638910e656267164f102af926e7a4cf072da080263f8888eba9a0a5d0e.
ZIP CRC and both listed checksums verified; source summary hash and all four
aggregate hashes match the earlier shared campaign summary. Pinned consumer,
reader, adapter and engine identifiers agree with the audit protocol.

| Stage | Epochs | Eligible repetitions | Policy outcomes | Mismatches/issues |
|---|---:|---:|---:|---:|
| initial | 1080 | 36 | 684 | 0/0 |
| missing_l2 | 480 | 16 | 304 | 0/0 |
| remaining | 6000 | 200 | 3800 | 0/0 |
| gpu1 | 3600 | 120 | 2280 | 0/0 |
| Total | 11160 | 372 | 7068 | 0/0 |

394856 reported checks (133920 exact metric checks, 156240 metadata checks);
all scoped checks passed. Duplicate initial archive produces identical
epochs, eligibility and outcomes. Mixed experiment scopes correctly rejected.
Verified report integrity, count sums and provenance consistency in chat;
actual consumer execution and raw archive validation performed locally only.
E01 complete for four full controlled archive scopes; not blanket R02
acceptance, no independent partial/final overlap, no companion or historical
NNI adapter acceptance. Bridges remain distinct from primary scientific seeds.
