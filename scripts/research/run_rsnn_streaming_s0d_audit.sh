#!/usr/bin/env bash
# S0d static caller census; no Python, training, tests or checkout.
# Run with bash, including from an immutable git show of this file.
set -euo pipefail
export LC_ALL=C
umask 077

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
PIN=d6ced7220c430dd820279c274907b3f8477a802f
TREE=80de4894615eeb79c3aafaf5c5675d5f7d0c8dd4
BASE="$ROOT/results/rsnn_streaming_s0d"

for cmd in git mktemp zip sha256sum wc date; do
    command -v "$cmd" >/dev/null || { echo "Missing command: $cmd" >&2; exit 1; }
done
if [[ "$(git rev-parse "$PIN^{tree}")" != "$TREE" ]]; then
    echo "Unexpected source tree; refusing audit." >&2
    exit 1
fi
git check-ignore -q "$BASE/probe" || { echo "Audit output is not ignored by Git." >&2; exit 1; }
mkdir -p "$BASE"
OUT="$(mktemp -d "$BASE/audit_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
ARCHIVE="${OUT}.zip"
trap 'echo "Audit incomplete; retained evidence: $OUT" >&2' ERR

git show -s --format='%H%n%T%n%s' "$PIN" > "$OUT/source_identity.txt"
git status --short --branch > "$OUT/local_status.txt"
git ls-tree -r --full-tree "$PIN" > "$OUT/tracked_tree.txt"

PATTERN='run_snn|grads_batch|compute_activity|check_activity|ClassificationMetrics|capture_classification|get_network_activity|compute_classification_accuracy|build_and_train|_eprop_(weight|input)_sink|refractory_rec|clamp_rec|threshold_rec|copy_layers|return_extended_recs|forward_diagnostics'
printf "%s\n" "$PATTERN" > "$OUT/search_pattern.txt"
git grep -n -I -E "$PATTERN" "$PIN" -- '*.py' '*.ipynb' '*.sh' > "$OUT/caller_inventory.txt"
git grep -l -I -E "$PATTERN" "$PIN" -- '*.py' '*.ipynb' '*.sh' > "$OUT/caller_files.txt"
wc -l "$OUT/"*.txt
(
    cd "$OUT"
    sha256sum ./*.txt > SHA256SUMS
    zip -q "$ARCHIVE" ./*.txt SHA256SUMS
    zip -T "$ARCHIVE"
)
sha256sum "$ARCHIVE" > "${ARCHIVE}.sha256"
trap - ERR
cat "${ARCHIVE}.sha256"
printf "\nUpload this archive:\n%s\n" "$ARCHIVE"
