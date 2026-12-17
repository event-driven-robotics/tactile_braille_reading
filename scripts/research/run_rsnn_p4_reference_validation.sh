#!/usr/bin/env bash
# Resource-conscious, permanent local W0-W2 candidate baseline.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
DEVICES=(cpu cuda:0)
STAGES=(W0 W1 W2)
REPEATS=3
ENCODED=""
CASE=""
usage() {
    cat <<'EOF'
Usage:
  bash scripts/research/run_rsnn_p4_reference_validation.sh \
      --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl

Options:
  --device both|cpu|cuda:0    default both; W0 uses the full available suite
  --stage all|W0|W1|W2       default all, in order
  --repeats N                W2 measured repetitions, minimum 3 (default 3)
  --case MODE                one W2 mode, requires --stage W2
  --trusted-encoded PATH     required for W2; exact audited local file only
  --help
EOF
}
while [[ $# -gt 0 ]]; do
    case "$1" in
        --device)
            case "${2:-}" in
                both) DEVICES=(cpu cuda:0) ;;
                cpu|cuda:0) DEVICES=("$2") ;;
                *) usage; exit 2 ;;
            esac
            shift 2 ;;
        --stage)
            case "${2:-}" in
                all) STAGES=(W0 W1 W2) ;;
                W0|W1|W2) STAGES=("$2") ;;
                *) usage; exit 2 ;;
            esac
            shift 2 ;;
        --repeats) REPEATS="${2:?Missing repeat count}"; shift 2 ;;
        --case) CASE="${2:?Missing case}"; shift 2 ;;
        --trusted-encoded) ENCODED="${2:?Missing data path}"; shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) usage; exit 2 ;;
    esac
done
if [[ ! "$REPEATS" =~ ^[0-9]+$ ]] || (( 10#$REPEATS < 3 )); then
    echo "Use at least three measured repetitions" >&2
    exit 2
fi
if [[ -n "$CASE" ]]; then
    if [[ "${STAGES[*]}" != W2 ]] || [[ ! "$CASE" =~ ^(bptt_linear|bptt_exponential|bellec|frenkel)$ ]]; then
        echo "--case requires --stage W2 and a valid mode" >&2
        exit 2
    fi
fi
if [[ " ${STAGES[*]} " == *" W2 "* ]]; then
    if [[ -z "$ENCODED" || ! -f "$ENCODED" ]]; then
        echo "W2 requires --trusted-encoded PATH to the audited dataset" >&2
        exit 2
    fi
    ENCODED="$(realpath "$ENCODED")"
fi

BASE="$ROOT/results/rsnn_performance/p4/reference"
mkdir -p "$BASE"
OUT="$(mktemp -d "$BASE/run_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
mkdir -p "$OUT"/{regression,correctness,timings}
PROBE="$ROOT/scripts/research/rsnn_p4_reference_probe.py"
export PYTHONHASHSEED=0 MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

finish() {
    rc=$?
    trap - EXIT INT TERM
    set +e
    printf '%s\n' "$rc" > "$OUT/exit_status.txt"
    git rev-parse HEAD > "$OUT/commit_end.txt"
    git status --short > "$OUT/git_status_end.txt"
    poetry run python "$PROBE" --stage report --output "$OUT" \
        > "$OUT/report_generation.log" 2>&1
    report_rc=$?
    if [[ "$report_rc" != 0 && "$rc" == 0 ]]; then rc=$report_rc; fi
    printf '%s\n' "$rc" > "$OUT/exit_status.txt"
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
trap 'exit 130' INT
trap 'exit 143' TERM
echo "Permanent evidence directory: $OUT"
printf '%s\n' "${STAGES[@]}" > "$OUT/requested_stages.txt"
printf '%s\n' "${DEVICES[@]}" > "$OUT/requested_devices.txt"
printf '%s\n' "$REPEATS" > "$OUT/requested_repeats.txt"
printf '%s\n' "$CASE" > "$OUT/requested_case.txt"
git rev-parse HEAD > "$OUT/commit.txt"
git status --short > "$OUT/git_status.txt"
(
    git log -1 --oneline
    poetry --version
    poetry run python --version
    if command -v lscpu >/dev/null; then lscpu; fi
    if command -v free >/dev/null; then free -h; fi
    if command -v nvidia-smi >/dev/null; then nvidia-smi; fi
) 2>&1 | tee "$OUT/environment.txt"

args=(--stage preflight --output "$OUT/manifest.json" --devices "${DEVICES[@]}" --repeats "$REPEATS")
if [[ -n "$ENCODED" ]]; then args+=(--trusted-encoded "$ENCODED"); fi
poetry run python "$PROBE" "${args[@]}" 2>&1 | tee "$OUT/00_preflight.log"
poetry run python -m compileall -q utils scripts \
    2>&1 | tee "$OUT/00_compile.log"

for stage in "${STAGES[@]}"; do
    if [[ "$stage" == W0 ]]; then
        poetry run python -m pytest scripts/tests -ra -q \
            --junitxml="$OUT/regression/w0.xml" \
            2>&1 | tee "$OUT/regression/w0.log"
        poetry run python "$PROBE" --stage W0 --junit "$OUT/regression/w0.xml" \
            --output "$OUT/regression/w0.json" 2>&1 | tee "$OUT/regression/w0_gate.log"
        continue
    fi
    for dev in "${DEVICES[@]}"; do
        tag="${dev%%:*}"
        if [[ "$stage" == W1 ]]; then
            poetry run python "$PROBE" --stage W1 --device "$dev" \
                --output "$OUT/correctness/w1_$tag.json" \
                2>&1 | tee "$OUT/correctness/w1_$tag.log"
        else
            args=(--stage W2 --device "$dev" --repeats "$REPEATS" \
                --trusted-encoded "$ENCODED" --output "$OUT/timings/w2_$tag.json")
            if [[ -n "$CASE" ]]; then args+=(--case "$CASE"); fi
            poetry run python "$PROBE" "${args[@]}" \
                2>&1 | tee "$OUT/timings/w2_$tag.log"
        fi
    done
done
# Recheck immutable scientific source at the end, not just at launch.
args=(--stage preflight --output "$OUT/manifest_end.json" --baseline-manifest "$OUT/manifest.json" --devices "${DEVICES[@]}" --repeats "$REPEATS")
if [[ -n "$ENCODED" ]]; then args+=(--trusted-encoded "$ENCODED"); fi
poetry run python "$PROBE" "${args[@]}" 2>&1 | tee "$OUT/99_source_recheck.log"
echo "Requested W0-W2 pilot stages completed. No R1 promotion."
