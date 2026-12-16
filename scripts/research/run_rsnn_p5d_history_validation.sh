#!/usr/bin/env bash
# P5d only. Preserve every attempt and stop at the review gate.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
ENCODED=""
PREVIOUS=""
MODE=""
REPEATS=3
usage() {
    echo "Usage: $0 --trusted-encoded PATH [--mode bptt_exponential|frenkel] [--repeats 3|5] [--cpu-confirm SCREEN_COMPARISON_JSON]"
}
while [[ $# -gt 0 ]]; do
    case "$1" in
        --trusted-encoded) ENCODED="${2:?Missing dataset}"; shift 2 ;;
        --mode) MODE="${2:?Missing mode}"; shift 2 ;;
        --repeats) REPEATS="${2:?Missing repeats}"; shift 2 ;;
        --cpu-confirm) PREVIOUS="${2:?Missing screen report}"; shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if [[ ! -f "$ENCODED" || ! "$REPEATS" =~ ^(3|5)$ ]] ||
   [[ -n "$MODE" && ! "$MODE" =~ ^(bptt_exponential|frenkel)$ ]] ||
   [[ -n "$PREVIOUS" && ! -f "$PREVIOUS" ]]; then
    usage >&2
    exit 2
fi
ENCODED="$(realpath "$ENCODED")"
BASE="$ROOT/results/rsnn_performance/p5/p5d_history"
mkdir -p "$BASE"
OUT="$(mktemp -d "$BASE/run_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
PROBE="$ROOT/scripts/research/rsnn_p5d_history_probe.py"
export PYTHONHASHSEED=0 MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
finish() {
    rc=$?
    trap - EXIT INT TERM
    set +e
    printf '%s\n' "$rc" > "$OUT/exit_status.txt"
    git rev-parse HEAD > "$OUT/commit_end.txt"
    git status --short > "$OUT/git_status_end.txt"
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
poetry run python -m py_compile "$PROBE" utils/neuron_models.py scripts/tests/test_rsnn_p5d_synaptic_history.py 2>&1 | tee "$OUT/00_syntax.log"
args=(--trusted-encoded "$ENCODED" --output "$OUT/comparison.json" --repeats "$REPEATS")
if [[ -n "$MODE" ]]; then args+=(--mode "$MODE"); fi
if [[ -z "$PREVIOUS" ]]; then
    poetry run python -m pytest scripts/tests/test_rsnn_p5d_synaptic_history.py -ra -q \
        --junitxml="$OUT/targeted.xml" 2>&1 | tee "$OUT/01_targeted.log"
else
    args+=(--cpu-confirm --block-size 5 --screen-report "$(realpath "$PREVIOUS")")
fi
poetry run python "$PROBE" "${args[@]}" 2>&1 | tee "$OUT/02_comparison.log"
if [[ -n "$PREVIOUS" ]]; then
    if poetry run python -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["disposition"]=="CONFIRMATION_READY_FOR_REVIEW" else 1)' "$OUT/comparison.json"; then
        poetry run python -m pytest scripts/tests -ra -q --junitxml="$OUT/full.xml" \
            2>&1 | tee "$OUT/03_full_suite.log"
        poetry run python -c 'import xml.etree.ElementTree as E,sys; r=E.parse(sys.argv[1]).getroot(); s=[r] if r.tag=="testsuite" else r.findall("testsuite"); assert sum(int(x.get("tests",0)) for x in s)==1833 and all(int(x.get(k,0))==0 for x in s for k in ("failures","errors","skipped"))' "$OUT/full.xml"
    else
        echo "CPU control requires review; full suite deferred."
    fi
fi
poetry run python - "$OUT/comparison.json" "$OUT/report.md" <<'PY' | tee "$OUT/summary.log"
import json
from pathlib import Path
import sys
d=json.loads(Path(sys.argv[1]).read_text())
lines=["# P5d - Synaptic history optimization", "",
       "Disposition: "+d["disposition"],
       "Reference: "+d["source"]["reference"],
       "Immediate predecessor: "+d["source"]["predecessor"],
       "Candidate: "+d["source"]["candidate"], "",
       "Targeted JUnit: "+str(d["targeted_tests"]), "",
       "Exact W1 configurations: "+str(sum(len(x) for x in d["W1"].values())), "",
       "| Mode | P5c median s | P5d median s | Paired runtime reduction | Peak allocated P5c MiB | P5d MiB | Peak reduction | Noise |",
       "|---|---:|---:|---:|---:|---:|---:|---|"]
for mode,row in d["W2"].items():
    s=row["summary"]
    a,b=s["peak_allocated"]["p5c"],s["peak_allocated"]["candidate"]
    peaks=f"{a/2**20:.3f} | {b/2**20:.3f} | {row['memory_reduction']:.2%}" if a is not None else "n/a | n/a | n/a"
    lines.append(f"| {mode} | {s['p5c_median']:.4f} | {s['candidate_median']:.4f} | {s['reduction']:.2%} | {peaks} | {s['noisy']} |")
lines+=["", "Full raw pairs, allocated/reserved memory, exact records and source/environment attestations: comparison.json and per-arm files.",
         "No automatic acceptance. CPU RSS/HWM is not a GPU allocated-peak metric."]
text="\n".join(lines)+"\n"
Path(sys.argv[2]).write_text(text)
print(text,end="")
PY
echo "P5d requested stage complete; review evidence before acceptance."
