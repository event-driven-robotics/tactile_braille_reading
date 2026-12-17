#!/usr/bin/env bash
# P5e.2 final clean memory pair and conditional W0; no timing campaign.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
if [[ $# != 2 || "$1" != "--trusted-encoded" || ! -f "$2" ]]; then
    echo "Usage: $0 --trusted-encoded PATH" >&2
    exit 2
fi
ENCODED="$(realpath "$2")"
BASE="$ROOT/results/rsnn_performance/p5/p5e2_inputs/final_validation"
DIAGNOSTIC="$ROOT/results/rsnn_performance/p5/p5e2_inputs/run_20261216_173946_8Ff0VO.zip"
mkdir -p "$BASE"
OUT="$(mktemp -d "$BASE/run_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
PROBE="$ROOT/scripts/research/rsnn_p5e2_final_probe.py"
export PYTHONHASHSEED=0 MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
finish() {
    rc=$?
    trap - EXIT INT TERM
    set +e
    git rev-parse HEAD > "$OUT/commit_end.txt" || rc=1
    git status --porcelain --untracked-files=all > "$OUT/git_status_end.txt" || rc=1
    if ! cmp -s "$OUT/commit.txt" "$OUT/commit_end.txt" || [[ -s "$OUT/git_status_end.txt" ]]; then
        rc=1
    fi
    if [[ "$rc" == 0 && (! -f "$OUT/comparison.json" || ! -f "$OUT/full_counts.json") ]]; then
        rc=1
    fi
    printf '%s\n' "$rc" > "$OUT/exit_status.txt"
    poetry run python - "$OUT" <<'PY' > "$OUT/report_generation.log" 2>&1
import json
from pathlib import Path
import sys
out=Path(sys.argv[1])
rc=int((out/"exit_status.txt").read_text())
lines=["# P5e.2 final validation","",
       "Result: "+("READY_FOR_REVIEW" if rc==0 else "FAILED_OR_GATE_NOT_MET"),
       "Exit status: "+str(rc),
       "One clean two-batch pair; no timing campaign.",""]
path=out/"comparison.json"
if path.exists():
    d=json.loads(path.read_text())
    lines+=["Comparison status: "+d["status"],
            "Disposition: "+str(d.get("disposition")),
            "Exact final scientific replay: "+str(d.get("exact_pair_final",False)),"",
            "| Role | Peak allocated MiB | Peak reserved MiB |",
            "|---|---:|---:|"]
    for role,arm in d["arms"].items():
        m=arm["memory_after"]
        lines.append(f"| {role} | {m['peak_allocated']/2**20:.3f} | {m['peak_reserved']/2**20:.3f} |")
    if "peak_reduction" in d:
        lines+=["","Allocated peak reduction: "+f"{100*d['peak_reduction']:.3f}%",
                "5% gate passed: "+str(d["memory_gate_passed"])]
    if "error" in d:
        lines+=["","Error:",d["error"]]
counts=out/"full_counts.json"
if counts.exists():
    lines+=["","Full regression: "+str(json.loads(counts.read_text()))]
lines+=["","Single observed pair, not a statistical performance or timing non-regression study.",
        "Clean peak measured over native training with capture=False; no per-phase peak resets.",
        "Review archive before formal acceptance. No automatic repeat."]
(out/"report.md").write_text("\n".join(lines)+"\n")
PY
    report_rc=$?
    if [[ "$report_rc" != 0 && "$rc" == 0 ]]; then
        rc=$report_rc
        printf '%s\n' "$rc" > "$OUT/exit_status.txt"
    fi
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
git status --porcelain --untracked-files=all > "$OUT/git_status.txt"
(
    poetry --version
    poetry run python --version
    nvidia-smi
) 2>&1 | tee "$OUT/environment.txt"
poetry run python -m py_compile "$PROBE" 2>&1 | tee "$OUT/00_syntax.log"
poetry run python "$PROBE" --trusted-encoded "$ENCODED" --diagnostic-archive "$DIAGNOSTIC" \
    --output "$OUT/comparison.json" 2>&1 | tee "$OUT/01_clean_memory.log"
poetry run python - "$OUT" <<'PY' 2>&1 | tee "$OUT/02_memory_gate.log"
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()/"scripts/research"))
import rsnn_p5e2_final_probe as probe
out=Path(sys.argv[1])
d=json.loads((out/"comparison.json").read_text())
if (d["status"]!="COMPLETE" or d["disposition"]!="READY_FOR_FULL_REGRESSION"
    or not d["exact_pair_final"] or not d["memory_gate_passed"]
    or set(d["arms"])!={"p5e1","candidate"}
    or not all(r["exact_historical_final"] and r["updates"]==2 for r in d["arms"].values())):
    raise AssertionError("Clean scientific/memory gate not met; no full suite or automatic retry")
probe.p4.require_exact(d["source"],probe.source())
print("Clean memory and exact scientific gates passed. Full regression once.")
PY
poetry run python -m pytest scripts/tests -ra -q --junitxml="$OUT/full.xml" \
    2>&1 | tee "$OUT/03_full_suite.log"
poetry run python - "$OUT" <<'PY' 2>&1 | tee "$OUT/04_final_gate.log"
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()/"scripts/research"))
import rsnn_p5e2_final_probe as probe
out=Path(sys.argv[1])
counts=probe.a.junit_counts(out/"full.xml")
probe.p4.save(out/"full_counts.json",counts)
if counts!=dict(tests=probe.FULL,failures=0,errors=0,skipped=0):
    raise AssertionError("Full regression gate failed: "+str(counts))
probe.p4.require_exact(json.loads((out/"comparison.json").read_text())["source"],probe.source())
print("Full regression and source gates passed:",counts)
PY
echo "P5e.2 final validation complete; review archive before formal closure."
