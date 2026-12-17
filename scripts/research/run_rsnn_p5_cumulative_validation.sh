#!/usr/bin/env bash
# Approved bounded P5 cumulative assessment. No automatic extensions.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
if [[ $# != 2 || "$1" != "--trusted-encoded" || ! -f "$2" ]]; then
    echo "Usage: $0 --trusted-encoded PATH" >&2
    exit 2
fi
ENCODED="$(realpath "$2")"
BASE="$ROOT/results/rsnn_performance/p5/cumulative"
mkdir -p "$BASE"
OUT="$(mktemp -d "$BASE/run_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
PROBE="$ROOT/scripts/research/rsnn_p5_cumulative_probe.py"
export PYTHONHASHSEED=0 MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
finish() {
    rc=$?
    trap - EXIT INT TERM
    set +e
    git rev-parse HEAD > "$OUT/commit_end.txt" || rc=1
    git status --porcelain --untracked-files=all > "$OUT/git_status_end.txt" || rc=1
    if ! cmp -s "$OUT/commit.txt" "$OUT/commit_end.txt" || [[ -s "$OUT/git_status_end.txt" ]]; then
        rc=1
    fi
    if [[ "$rc" == 0 && ! -f "$OUT/comparison.json" ]]; then
        rc=1
    fi
    printf '%s\n' "$rc" > "$OUT/exit_status.txt"
    poetry run python "$PROBE" --report --output "$OUT" > "$OUT/report_generation.log" 2>&1
    report_rc=$?
    if [[ "$report_rc" != 0 ]]; then
        if [[ "$rc" == 0 ]]; then rc=$report_rc; fi
        printf '%s\n' "$rc" > "$OUT/exit_status.txt"
        printf '\nReport generation failed; see report_generation.log. Final exit: %s\n' "$rc" >> "$OUT/report.md"
    fi
    (cd "$OUT" && zip -q -r "$OUT.zip" .)
    zip_rc=$?
    if [[ "$zip_rc" == 0 ]]; then
        sha256sum "$OUT.zip" > "$OUT.zip.sha256"
        hash_rc=$?
        if [[ "$hash_rc" == 0 ]]; then
            echo "Evidence archive: $OUT.zip"
        else
            if [[ "$rc" == 0 ]]; then rc=$hash_rc; fi
            printf '%s\n' "$rc" > "$OUT/exit_status.txt"
        fi
    else
        if [[ "$rc" == 0 ]]; then rc=$zip_rc; fi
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
git status --porcelain --untracked-files=all > "$OUT/git_status.txt"
if [[ -s "$OUT/git_status.txt" ]]; then
    echo "Clean checkout required; do not discard local work." >&2
    exit 1
fi
(
    poetry --version
    poetry run python --version
    nvidia-smi
) 2>&1 | tee "$OUT/environment.txt"
bash -n "$0" 2>&1 | tee "$OUT/00_shell_syntax.log"
# Compile in memory; do not leave bytecode in the checkout.
poetry run python -c 'from pathlib import Path; import sys; p=Path(sys.argv[1]); compile(p.read_bytes(), str(p), "exec")' "$PROBE" \
    2>&1 | tee "$OUT/01_python_syntax.log"
poetry run python "$PROBE" --trusted-encoded "$ENCODED" --output "$OUT" \
    2>&1 | tee "$OUT/02_assessment.log"
poetry run python - "$OUT" <<'PY' 2>&1 | tee "$OUT/03_final_gate.log"
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()/"scripts/research"))
import rsnn_p5_cumulative_probe as p
out=Path(sys.argv[1])
r=json.loads((out/"comparison.json").read_text())
assert r["status"]=="COMPLETE" and r["disposition"]=="READY_FOR_REVIEW"
assert r["scientific_capture_gate"]=="PASS" and r["exported_files_end_verified"]
assert r["executed"]==dict(executions=144,updates=264)
assert set(r["W1"])==set(p.DEVICES)
assert all(set(v)==set(p.configs("W1")) and all(x["exact"] for x in v.values())
           for v in r["W1"].values())
assert len(r["captures"])==10 and all(v["exact"] for v in r["captures"].values())
assert len(r["warmups"])==8 and all(v["exact_final"] for v in r["warmups"].values())
assert set(r["W2a"])=={d+"/"+m for d in p.DEVICES for m in p.p4.MODES}
assert all(v["exact_final_pairs"]==3 and "timing" in v and "memory" in v for v in r["W2a"].values())
assert set(r["W2b"])=={"cuda:0/bellec","cuda:0/frenkel"}
assert all(v["exact_final_pairs"]==1 for v in r["W2b"].values())
assert r["W0"]["counts"]==p.COUNTS and p.check_junit((out/"full.xml").read_bytes())==p.COUNTS
p.p4.require_exact(r["source"],p.source())
print("All approved workloads completed; no automatic performance acceptance or follow-up.")
PY
echo "Cumulative assessment complete; review report and archive."
