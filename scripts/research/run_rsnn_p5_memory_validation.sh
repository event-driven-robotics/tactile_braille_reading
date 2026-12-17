#!/usr/bin/env bash
# P5.0 only: four phase diagnostics, four clean controls, permanent evidence.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
usage() {
    echo "Usage: bash scripts/research/run_rsnn_p5_memory_validation.sh --trusted-encoded PATH"
}
if [[ $# -eq 1 && ( "$1" == "--help" || "$1" == "-h" ) ]]; then
    usage
    exit 0
fi
if [[ $# -ne 2 || "$1" != "--trusted-encoded" ]]; then
    usage >&2
    exit 2
fi
if [[ ! -f "$2" ]]; then
    echo "Audited local dataset not found: $2" >&2
    exit 2
fi
ENCODED="$(realpath "$2")"
BASE="$ROOT/results/rsnn_performance/p5/memory"
mkdir -p "$BASE"
OUT="$(mktemp -d "$BASE/run_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
PROBE="$ROOT/scripts/research/rsnn_p5_memory_probe.py"
export PYTHONHASHSEED=0 MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

finish() {
    rc=$?
    trap - EXIT INT TERM
    set +e
    printf '%s\n' "$rc" > "$OUT/exit_status.txt"
    git rev-parse HEAD > "$OUT/commit_end.txt"
    git status --short > "$OUT/git_status_end.txt"
    poetry run python "$PROBE" --report "$OUT" > "$OUT/report_generation.log" 2>&1
    report_rc=$?
    if [[ "$report_rc" != 0 && "$rc" == 0 ]]; then rc=$report_rc; fi
    printf '%s\n' "$rc" > "$OUT/exit_status.txt"
    (cd "$OUT" && zip -q -r "$OUT.zip" .)
    zip_rc=$?
    if [[ "$zip_rc" == 0 ]]; then
        sha256sum "$OUT.zip" > "$OUT.zip.sha256"
        echo "Evidence archive: $OUT.zip"
    else
        echo "ZIP failed; raw evidence remains at $OUT" >&2
        if [[ "$rc" == 0 ]]; then rc=$zip_rc; fi
        printf '%s\n' "$rc" > "$OUT/exit_status.txt"
    fi
    echo "Validation exit status: $rc"
    echo "Permanent evidence: $OUT"
    exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "Permanent evidence directory: $OUT"
git rev-parse HEAD > "$OUT/commit.txt"
git status --short > "$OUT/git_status.txt"
(
    git log -1 --oneline
    poetry --version
    poetry run python --version
    if command -v nvidia-smi >/dev/null; then nvidia-smi; fi
) 2>&1 | tee "$OUT/environment.txt"
poetry run python -m py_compile "$PROBE" \
    2>&1 | tee "$OUT/00_syntax.log"
poetry run python "$PROBE" --trusted-encoded "$ENCODED" --output "$OUT/memory.json" \
    2>&1 | tee "$OUT/01_memory.log"
echo "P5.0 diagnostics completed; no optimization implemented."
