#!/usr/bin/env bash
# Exactly one captured Frenkel update per pinned revision. No timing repeats.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
ENCODED=""
SCREEN=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --trusted-encoded) ENCODED="${2:?Missing dataset}"; shift 2 ;;
        --screen-report) SCREEN="${2:?Missing screen report}"; shift 2 ;;
        --help|-h) echo "Usage: $0 --trusted-encoded PATH --screen-report PATH"; exit 0 ;;
        *) echo "Unexpected option: $1" >&2; exit 2 ;;
    esac
done
if [[ ! -f "$ENCODED" || ! -f "$SCREEN" ]]; then
    echo "Audited dataset and original comparison.json required" >&2
    exit 2
fi
ENCODED="$(realpath "$ENCODED")"
SCREEN="$(realpath "$SCREEN")"
BASE="$ROOT/results/rsnn_performance/p5/p5d_history/phase_memory"
mkdir -p "$BASE"
OUT="$(mktemp -d "$BASE/run_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
PROBE="$ROOT/scripts/research/rsnn_p5d_phase_memory_probe.py"
export PYTHONHASHSEED=0 MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
finish() {
    rc=$?
    trap - EXIT INT TERM
    set +e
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
    elif [[ "$rc" == 0 ]]; then
        rc=$zip_rc
        printf '%s\n' "$rc" > "$OUT/exit_status.txt"
    fi
    echo "Exit status: $rc"
    echo "Permanent evidence: $OUT"
    exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "Permanent evidence: $OUT"
git rev-parse HEAD > "$OUT/commit.txt"
git status --short > "$OUT/git_status.txt"
(
    poetry --version
    poetry run python --version
    if command -v nvidia-smi >/dev/null; then nvidia-smi; fi
) 2>&1 | tee "$OUT/environment.txt"
poetry run python -m py_compile "$PROBE" 2>&1 | tee "$OUT/00_syntax.log"
poetry run python "$PROBE" --trusted-encoded "$ENCODED" --screen-report "$SCREEN" \
    --output "$OUT/memory.json" 2>&1 | tee "$OUT/01_memory.log"
echo "P5d phase diagnostic complete; review before retention decision."
