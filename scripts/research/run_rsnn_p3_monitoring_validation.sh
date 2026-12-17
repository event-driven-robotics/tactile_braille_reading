#!/usr/bin/env bash
# Permanent local D26/D30/D31 evidence. Run from any working directory.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
if [[ "$(git branch --show-current)" != "research/rsnn-performance" ]]; then
    echo "Expected research/rsnn-performance branch" >&2
    exit 2
fi
BASE="$ROOT/results/rsnn_performance/p3/monitoring"
mkdir -p "$BASE"
OUT="$(mktemp -d "$BASE/run_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
echo "Permanent evidence directory: $OUT"

finish() {
    rc=$?
    trap - EXIT
    set +e
    printf '%s\n' "$rc" > "$OUT/exit_status.txt"
    git rev-parse HEAD > "$OUT/commit_end.txt"
    git status --short > "$OUT/git_status_end.txt"
    (
        cd "$OUT"
        zip -q -r "$OUT.zip" .
    )
    zip_rc=$?
    if [[ "$zip_rc" == 0 ]]; then
        sha256sum "$OUT.zip" > "$OUT.zip.sha256"
        echo "Evidence archive: $OUT.zip"
    else
        echo "ZIP failed; raw evidence remains at $OUT" >&2
        if [[ "$rc" == 0 ]]; then rc=$zip_rc; fi
    fi
    echo "Validation exit status: $rc"
    echo "Permanent evidence: $OUT"
    exit "$rc"
}
trap finish EXIT

git rev-parse HEAD > "$OUT/commit.txt"
git status --short > "$OUT/git_status.txt"
(
    git log -1 --oneline
    poetry run python --version
    poetry run python -m compileall -q utils scripts
    echo "Syntax validation passed."
) 2>&1 | tee "$OUT/00_preflight.log"

poetry run python -m pytest scripts/tests/test_rsnn_monitoring.py -ra -vv \
    2>&1 | tee "$OUT/01_monitoring_tests.log"

poetry run python -m pytest scripts/tests -ra -q \
    2>&1 | tee "$OUT/02_full_suite.log"

for dev in cpu cuda:0; do
    tag="$dev"
    if [[ "$dev" == "cuda:0" ]]; then tag=cuda; fi
    poetry run python scripts/research/rsnn_p3_monitoring_probe.py \
        --device "$dev" --output "$OUT/monitoring_$tag.json" \
        2>&1 | tee "$OUT/monitoring_$tag.log"
done

echo "All validation gates completed."
