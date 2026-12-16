#!/usr/bin/env bash
# P5a: exact-first independent R1 comparison; screen before confirmation.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
STAGE=screen
REPEATS=3
ENCODED=""
PREVIOUS=""
MODE=""
usage() {
    cat <<'EOF'
Usage:
  bash scripts/research/run_rsnn_p5a_refractory_validation.sh --trusted-encoded PATH
Options:
  --stage screen|confirm    default screen; confirm requires promising screen
  --repeats 3|5             default 3; targeted extensions in new evidence folder
  --mode bptt_exponential|frenkel  screen a single mode on follow-up only
  --screen-report PATH      required for confirmation, retained comparison.json
  --trusted-encoded PATH    exact audited local source, required
EOF
}
while [[ $# -gt 0 ]]; do
    case "$1" in
        --stage) STAGE="${2:?Missing stage}"; shift 2 ;;
        --repeats) REPEATS="${2:?Missing repetitions}"; shift 2 ;;
        --mode) MODE="${2:?Missing mode}"; shift 2 ;;
        --screen-report) PREVIOUS="${2:?Missing report}"; shift 2 ;;
        --trusted-encoded) ENCODED="${2:?Missing data path}"; shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if [[ "$STAGE" != screen && "$STAGE" != confirm ]] ||
   [[ "$REPEATS" != 3 && "$REPEATS" != 5 ]] ||
   [[ -z "$ENCODED" || ! -f "$ENCODED" ]]; then
    usage >&2
    exit 2
fi
if [[ -n "$MODE" && ( "$STAGE" != screen || ! "$MODE" =~ ^(bptt_exponential|frenkel)$ ) ]]; then
    usage >&2
    exit 2
fi
if [[ "$STAGE" == confirm ]]; then
    if [[ -z "$PREVIOUS" || ! -f "$PREVIOUS" ]]; then
        usage >&2
        exit 2
    fi
    PREVIOUS="$(realpath "$PREVIOUS")"
elif [[ -n "$PREVIOUS" ]]; then
    usage >&2
    exit 2
fi
ENCODED="$(realpath "$ENCODED")"
BASE="$ROOT/results/rsnn_performance/p5/p5a_refractory"
mkdir -p "$BASE"
OUT="$(mktemp -d "$BASE/run_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
PROBE="$ROOT/scripts/research/rsnn_p5a_refractory_probe.py"
export PYTHONHASHSEED=0 MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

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
printf '%s\n' "$STAGE" > "$OUT/requested_stage.txt"
printf '%s\n' "$REPEATS" > "$OUT/requested_repeats.txt"
printf '%s\n' "$MODE" > "$OUT/requested_mode.txt"
git rev-parse HEAD > "$OUT/commit.txt"
git status --short > "$OUT/git_status.txt"
(
    git log -1 --oneline
    poetry --version
    poetry run python --version
    if command -v nvidia-smi >/dev/null; then nvidia-smi; fi
) 2>&1 | tee "$OUT/environment.txt"
poetry run python -m py_compile "$PROBE" utils/neuron_models.py scripts/tests/test_rsnn_p5a_refractory.py \
    2>&1 | tee "$OUT/00_syntax.log"

if [[ "$STAGE" == screen ]]; then
    poetry run python -m pytest scripts/tests/test_rsnn_p5a_refractory.py -ra -q \
        --junitxml="$OUT/targeted.xml" 2>&1 | tee "$OUT/01_targeted.log"
fi
args=(--stage "$STAGE" --trusted-encoded "$ENCODED" --repeats "$REPEATS" --output "$OUT/comparison.json")
if [[ -n "$MODE" ]]; then args+=(--modes "$MODE"); fi
if [[ -n "$PREVIOUS" ]]; then args+=(--screen-report "$PREVIOUS"); fi
poetry run python "$PROBE" "${args[@]}" 2>&1 | tee "$OUT/02_comparison.log"
if [[ "$STAGE" == confirm ]]; then
    # Only a surviving, non-regressing CPU control warrants full W0.
    if poetry run python -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["disposition"]=="CONFIRMATION_READY_FOR_REVIEW" else 1)' "$OUT/comparison.json"; then
        poetry run python -m pytest scripts/tests -ra -q --junitxml="$OUT/full.xml" \
            2>&1 | tee "$OUT/03_full_suite.log"
        poetry run python -c 'import xml.etree.ElementTree as E,sys; r=E.parse(sys.argv[1]).getroot(); s=[r] if r.tag=="testsuite" else r.findall("testsuite"); assert sum(int(x.get("tests",0)) for x in s)==1712 and all(int(x.get(k,0))==0 for x in s for k in ("failures","errors","skipped"))' "$OUT/full.xml"
    else
        echo "Confirmation noisy or regressing; full suite deferred for review."
    fi
fi
echo "P5a requested stage completed. Review evidence before acceptance."
